"""Checks using fictional timelines and score matrices only."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from continuity import comparison_bucket
from evaluate import exact
from pairs import candidates, train_pairs


class Adjacent(unittest.TestCase):
    """Use day numbers as a small, fully synthetic calendar."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "model_input").mkdir()

    def table(self, name, columns, data):
        with (self.root / name).open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            w.writerow(columns.split())
            w.writerows(data)

    def build(self, visits, images):
        self.table(
            "patient_index.csv",
            "subject_id split n_matched_encounters",
            [("toy", "train", 3)],
        )
        self.table(
            "encounter_index.csv",
            "subject_id split hadm_id admittime dischtime admission_valid",
            [("toy", "train", v, day(a), day(b), ok) for v, a, b, ok in visits],
        )
        with (self.root / "model_input/train.jsonl").open("w", encoding="utf8") as f:
            for visit, study, start in images:
                record = dict(
                    subject_id="toy",
                    hadm_id=visit,
                    study_id=study,
                    time_min=day(start),
                    split="train",
                    method="inpatient",
                )
                f.write(json.dumps(record) + "\n")
        return list(candidates(self.root))

    def test_no_bridging_across_unimaged_admission(self):
        self.assertEqual(
            self.build(
                [("A", 1, 3, 1), ("B", 5, 7, 1), ("C", 9, 11, 1)],
                [("A", "blue", 2), ("C", "orange", 10)],
            ),
            [],
        )

    def test_touching_or_invalid(self):
        studies = [("A", "blue", 2), ("B", "orange", 6)]
        self.assertFalse(self.build([("A", 1, 4, 1), ("B", 4, 8, 1)], studies))
        self.assertFalse(self.build([("A", 1, 3, 1), ("B", 5, 7, 1), ("C", 9, 8, 0)], studies))

    def test_endpoints_and_index_check(self):
        rows = self.build(
            [("B", 5, 9, 1), ("A", 1, 4, 1)],
            [("A", "green", 3), ("B", "red", 7), ("B", "yellow", 6), ("A", "blue", 2)],
        )
        self.assertEqual(rows[0][4:6], ("green", "yellow"))
        pairs = train_pairs(self.root, None, self.root)
        self.assertEqual(train_pairs(self.root, pairs, self.root), pairs)
        pairs.write_text(pairs.read_text().replace("green", "blue"), encoding="utf8")
        with self.assertRaises(RuntimeError):
            train_pairs(self.root, pairs, self.root)

    def test_tied_endpoint_flagged(self):
        rows = self.build(
            [("A", 1, 4, 1), ("B", 5, 9, 1)],
            [("A", "green", 3), ("A", "blue", 3), ("B", "red", 6)],
        )
        self.assertEqual(rows[0][8], "1")


def day(n):
    return f"2000-01-{n:02d}"


class Diagnostics(unittest.TestCase):
    def test_exact_null(self):
        self.assertEqual(exact([np.eye(2), np.eye(2)])["upper_exact"], 0.25)
        fixed = np.array([[1, 0], [1, 0]])
        self.assertEqual(exact([fixed])["pmf_hits"], {1: 1.0})
        with self.assertRaises(RuntimeError):
            exact([np.ones((2, 2))])

    def test_comparison_scope(self):
        self.assertEqual(comparison_bucket("FINDINGS: Prior film."), "no_heading")
        self.assertEqual(
            comparison_bucket("COMPARISON: No prior film.\nFINDINGS: Toy text."),
            "negative_or_unavailable_word",
        )
        self.assertEqual(comparison_bucket("COMPARISON: Prior film."), "prior_or_imaging_word")


if __name__ == "__main__":
    unittest.main()
