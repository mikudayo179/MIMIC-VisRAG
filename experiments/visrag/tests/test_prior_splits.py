"""Synthetic partition checks. No clinical data or model inputs."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prior_timing as pt
from support import key_rows, read, sha


def date(i):
    return f"2001-03-{i:02d} 12:00:00"


def table(path, data):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


class SplitChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.co = self.root / "metadata"
        self.idx = self.root / "pairs"
        self.idx.mkdir()
        (self.co / "model_input").mkdir(parents=True)
        self.build()

    def build(self, split="validate"):
        base = dict(subject_id="person", split=split)
        self.metadata = {
            "patient_index.csv": [dict(base, n_matched_encounters="4", n_encounters="4")],
            "encounter_index.csv": [],
            "study_encounter_link.csv": [],
            "image_index.csv": [],
            "model_input/held_duplicate_text.csv": [dict(split=split, study_id="duplicate")],
        }
        for i, s in enumerate("abcd"):
            t = 4 * i + 2
            self.metadata["encounter_index.csv"].append(
                dict(
                    base,
                    hadm_id=s.upper(),
                    admission_valid="1",
                    admittime=date(t - 1),
                    dischtime=date(t + 1),
                )
            )
            self.metadata["study_encounter_link.csv"].append(
                dict(
                    base,
                    study_id=s,
                    hadm_id=s.upper(),
                    eligible="1",
                    status="unique_match",
                    time_min=date(t),
                    time_max=date(t),
                    missing_image_times="0",
                    n_timestamps="1",
                    n_images="2",
                    ed_status="no_event",
                    window_start=date(t - 1),
                    window_end=date(t + 1),
                )
            )
            for angle in ["LATERAL", "PA" if s == "a" else " ap "]:
                self.metadata["image_index.csv"].append(
                    dict(
                        base, study_id=s, source_split=split, ViewPosition=angle, image_time=date(t)
                    )
                )
        self.data = [
            dict(
                zip(
                    pt.FIELDS,
                    (
                        split,
                        "person",
                        a.upper(),
                        b.upper(),
                        a,
                        b,
                        "1",
                        "1",
                        "0",
                        str(int(a == "a")),
                    ),
                    strict=True,
                )
            )
            for a, b in zip("abc", "bcd")
        ]
        self.split = split
        self.path = self.idx / f"pairs_{split}.csv"
        self.refresh()

    def refresh(self):
        outputs = {}
        for name, data in self.metadata.items():
            table(self.co / name, data)
            outputs[name] = {"sha256": sha(self.co / name)}
        mf = self.co / "run_manifest.json"
        mf.write_text(json.dumps(dict(outputs=outputs)), encoding="utf8")
        table(self.path, self.data)
        self.record = dict(
            sources=sha(mf),
            files={self.path.name: sha(self.path)},
            counts={self.split: dict(pairs=len(self.data), patients=1, timestamp_ties=0)},
        )
        self.record_path = self.idx / "build_record.json"
        self.record_path.write_text(json.dumps(self.record), encoding="utf8")

    def load(self):
        return pt.load_pairs(self.co, self.path, self.split)

    def test_train_remains_default(self):
        self.build("train")
        self.assertEqual(pt.load_pairs(self.co, self.path), self.data)

    def test_nontrain_never_falls_back(self):
        with patch.object(pt, "candidates", side_effect=AssertionError):
            for split in ("test", "validate", "validation"):
                with self.assertRaises(RuntimeError):
                    pt.load_pairs(self.co, None, split)
            with self.assertRaises(RuntimeError):
                pt.load_pairs(self.co, self.path, "test")

    def test_split_on_every_row(self):
        self.data[-1]["split"] = "train"
        self.refresh()
        with self.assertRaises(RuntimeError):
            self.load()

    def test_provenance_and_counts(self):
        for change in ("sources", "files", "counts", "corpus"):
            self.refresh()
            if change == "sources":
                self.record["sources"] = "bad"
            elif change == "files":
                self.record["files"][self.path.name] = "bad"
            elif change == "counts":
                self.record["counts"][self.split]["pairs"] = 2
            else:
                (self.co / "image_index.csv").write_bytes(b"")
            self.record_path.write_text(json.dumps(self.record), encoding="utf8")
            with self.assertRaises(RuntimeError):
                self.load()

    def test_owner_consistency(self):
        for name, field in [
            ("patient_index.csv", "split"),
            ("encounter_index.csv", "split"),
            ("study_encounter_link.csv", "split"),
            ("image_index.csv", "source_split"),
            ("image_index.csv", "split"),
        ]:
            self.build()
            self.metadata[name][-1][field] = "train"
            self.refresh()
            with self.assertRaises(RuntimeError):
                people = pt.check_visits(self.co, self.load(), self.split)
                pt.indices(self.co, people, self.split)

    def test_no_skipping_admissions_or_duplicates(self):
        self.data[0]["current_hadm_id"] = "C"
        self.refresh()
        with self.assertRaises(RuntimeError):
            pt.check_visits(self.co, self.load(), self.split)
        self.build()
        self.metadata["model_input/held_duplicate_text.csv"][0]["study_id"] = "b"
        self.refresh()
        with self.assertRaises(RuntimeError):
            pt.check_visits(self.co, self.load(), self.split)

    def test_endpoint_tie_and_duplicate_pairs(self):
        self.data[0]["time_tie"] = "1"
        self.refresh()
        with self.assertRaises(RuntimeError):
            self.load()
        self.data[0] = self.data[1].copy()
        self.refresh()
        with self.assertRaises(RuntimeError):
            self.load()

    def test_private_export_partition_reason_and_earliest(self):
        for split in ("validate", "test"):
            self.build(split)
            people = pt.check_visits(self.co, self.load(), split)
            history, views = pt.indices(self.co, people, split)
            decisions = []
            groups, chosen = pt.by_person(self.load(), history, views, split, decisions=decisions)
            summary = pt.report(groups, split)
            if pt.os.name == "nt":
                blocked = self.root / f"blocked_{split}"
                with patch.object(pt, "restrict_windows_output", side_effect=PermissionError):
                    with self.assertRaises(PermissionError):
                        pt.save_private(blocked, self.co, self.path, summary, chosen, decisions)
                self.assertEqual(list(blocked.iterdir()), [])
            dest = self.root / split
            pt.save_private(dest, self.co, self.path, summary, chosen, decisions)
            self.assertEqual(read(dest / "summary.json")["partition"], split)
            self.assertEqual(read(dest / "screening.json")["reasons"]["eligible"], 2)
            records = list(key_rows(dest / f"pair_screening_{split}.csv"))
            self.assertEqual(
                [r["reason"] for r in records], ["no_shared_frontal", "eligible", "eligible"]
            )
            self.assertEqual([r["earliest"] for r in records], ["0", "1", "0"])
            chosen = list(key_rows(dest / f"review_candidates_{split}.csv"))
            self.assertEqual(len(chosen), 1)
            self.assertEqual(chosen[0]["prior_last_study_id"], "b")
            self.assertFalse((dest / "review_candidates_train.csv").exists())
            with self.assertRaises(ValueError):
                pt.save_private(dest, self.co, self.path, summary, chosen, decisions)


if __name__ == "__main__":
    unittest.main()
