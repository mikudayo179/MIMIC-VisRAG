"""Isolated rule tests. Test inputs never enter a research output."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import quality
import sources
import timelines
from clinical import prepare
from linkage import interval, link, rows, stamp


def visit(key, start="10:00", end="13:00"):
    return dict(
        hadm_id=key,
        admittime=f"2000-01-01 {start}:00",
        dischtime=f"2000-01-01 {end}:00",
        admission_valid=1,
        registration_valid=0,
    )


def decide(times, visits, events=()):
    return link(
        dict(in_patients=1, encounters=visits, ed_events=events), [stamp("20000101", s) for s in times]
    )


class Rules(unittest.TestCase):
    def test_fractional_time(self):
        self.assertEqual(stamp("20000101", "93001.12500000001"), "2000-01-01 09:30:01.125000")

    def test_invalid(self):
        for time in ["", "236060", "240000", "NaN", "-1", "1e2", None, "  "]:
            self.assertEqual(stamp("20000101", time), "")
        self.assertEqual(stamp("20000230", "123456"), "")
        self.assertFalse(interval("2000-01-01", "2000-01-02"))
        self.assertFalse(interval("2000-01-02 12:00:00", "2000-01-01 12:00:00"))

    def test_missing_view_time(self):
        self.assertEqual(decide(["103000", ""], [visit("a")])["status"], "time_missing")

    def test_subsecond_conflict(self):
        x = decide(["110000.1", "110000.2"], [visit("a")])
        self.assertEqual((x["status"], x["hadm_id"]), ("time_conflict", ""))

    def test_same_time_two_views(self):
        self.assertEqual(decide(["110000", "110000.000"], [visit("a")])["hadm_id"], "a")

    def test_multiple_visits(self):
        v = [visit("prior", "07:00", "09:00"), visit("later")]
        self.assertEqual(decide(["120000"], v)["hadm_id"], "later")

    def test_overlapping_windows(self):
        x = decide(["120000"], [visit("one"), visit("two")])
        self.assertEqual(
            (x["status"], x["candidate_hadm_ids"], x["hadm_id"]), ("ambiguous", "one|two", "")
        )

    def test_endpoints(self):
        for t in ["100000", "130000"]:
            self.assertEqual(decide([t], [visit("a")])["hadm_id"], "a")
        self.assertEqual(decide(["130000.000001"], [visit("a")])["status"], "unmatched")
        self.assertEqual(
            decide(["130000"], [visit("a"), visit("b", "13:00", "15:00")])["status"], "ambiguous"
        )

    def test_ed_separate(self):
        ed = dict(
            transfer_id="e", hadm_id="a", intime="2000-01-01 08:00:00", outtime="2000-01-01 09:59:00"
        )
        v = visit("a")
        v.update(registration_valid=1, edregtime=ed["intime"], edouttime=ed["outtime"])
        x = decide(["090000"], [v], [ed])
        self.assertEqual(
            (x["status"], x["ed_status"], x["hadm_id"], x["stay_id"]),
            ("unmatched", "pre_admission", "", ""),
        )
        ed["hadm_id"] = ""
        self.assertEqual(decide(["090000"], [], [ed])["ed_status"], "ed_only")

    def test_ed_disagreement(self):
        ed = dict(
            transfer_id="event",
            hadm_id="other",
            intime="2000-01-01 10:00:00",
            outtime="2000-01-01 11:30:00",
        )
        x = decide(["110000"], [visit("a")], [ed])
        self.assertEqual((x["status"], x["hadm_id"]), ("ambiguous", ""))


class Files(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "private"
        self.stage = self.out / "staging"
        self.stage.mkdir(parents=True)
        self.table("patients", "subject_id", [["1"], ["2"]])
        self.table(
            "admissions",
            "subject_id hadm_id admittime dischtime edregtime edouttime",
            [["1", "v", "2000-01-01 10:00:00", "2000-01-01 13:00:00", "", ""]],
        )
        self.table("transfers", "eventtype subject_id hadm_id transfer_id intime outtime", [])
        for name in ("diagnoses_icd", "procedures_icd"):
            self.table(name, "subject_id hadm_id", [])
        self.metadata = "mimic-cxr-2.0.0-metadata"
        self.keys = "subject_id study_id dicom_id StudyDate StudyTime ViewPosition Rows Columns"
        self.row = ["1", "7", "a", "20000101", "120000", "AP", "1", "1"]
        self.table(self.metadata, self.keys, [self.row])
        self.table(
            "mimic-cxr-2.0.0-split", "subject_id study_id dicom_id split", [["1", "7", "a", "train"]]
        )
        self.table(
            "file_audit",
            "image_path image_bytes status",
            [["files/p1/p1/s7/a.jpg", 1, "size_ok"]],
            self.stage,
        )

    def table(self, name, keys, records, folder=None):
        with ((folder or self.root) / (name + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys.split())
            w.writerows(records)

    def test_missing_report_keeps_link(self):
        prepare(self.root, self.root, self.stage)
        sources.reports(self.root, self.stage)
        timelines.build(self.root, self.out)
        r = next(rows(self.out / "study_encounter_link.csv"))
        self.assertEqual(
            (r["hadm_id"], r["status"], r["report_status"], r["eligible"]),
            ("v", "unique_match", "missing", "0"),
        )
        self.assertEqual(len(list(rows(self.out / "file_issues.csv"))), 1)
        self.assertEqual(quality.validate(self.out)["matched"]["study_id"], 1)

    def test_duplicate_image(self):
        self.table(self.metadata, self.keys, [self.row, self.row])
        with self.assertRaisesRegex(ValueError, "Duplicate DICOM"):
            timelines.build(self.root, self.out)

    def test_cross_patient_study(self):
        other = ["2", "7", "b", *self.row[3:]]
        self.table(self.metadata, self.keys, [self.row, other])
        with self.assertRaisesRegex(ValueError, "Cross-patient"):
            timelines.build(self.root, self.out)

    def test_wrong_split_patient(self):
        self.table(
            "mimic-cxr-2.0.0-split", "subject_id study_id dicom_id split", [["2", "7", "a", "train"]]
        )
        with self.assertRaisesRegex(ValueError, "Metadata/split"):
            timelines.build(self.root, self.out)

    def test_empty_report(self):
        p = self.root / "files/p1/p1"
        p.mkdir(parents=True)
        (p / "s7.txt").write_text("  ")
        sources.reports(self.root, self.stage)
        self.assertEqual(
            json.loads((self.stage / "reports.jsonl").read_text())["report_status"], "empty"
        )


if __name__ == "__main__":
    unittest.main()
