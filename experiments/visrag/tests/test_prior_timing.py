"""All examples are fictional. No access to study data is required."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prior_timing import (
    Interval,
    by_person,
    classify,
    distribution,
    report,
    save_private,
)


def day(n):
    return f"2000-01-{n:02d} 00:00:00"


def study(t, admission="", last=None):
    return dict(
        time_min=day(t),
        time_max=day(last or t),
        status="unique_match" if admission else "unmatched",
        hadm_id=admission,
        eligible="1" if admission else "0",
        missing_image_times="0",
        ed_status="no_event",
        window_start=day(t - 1),
        window_end=day(t + 1),
    )


def ed(t, visit):
    return dict(
        study(t),
        ed_status="pre_admission",
        ed_hadm_id=visit,
        registration_hadm_ids=visit,
        intime=day(t),
        outtime=day(t + 1),
        edregtime=day(t),
        edouttime=day(t + 1),
    )


class Timing(unittest.TestCase):
    def score(self, **extras):
        history = dict(a=study(2, "old"), b=study(10, "new"), **extras)
        return classify(history, "a", "b", True)

    def test_later_images_do_not_count(self):
        self.assertTrue(self.score(late=study(12)).eligible)

    def test_ed_is_latest(self):
        x = self.score(earlier=study(4), emergency=ed(8, "new"))
        self.assertEqual(x.category, "latest_current_ed")
        self.assertEqual((x.ed_hours, x.previous_hours), (48, 192))
        self.assertFalse(x.eligible)

    def test_do_not_backfill_earlier_ed(self):
        x = self.score(emergency=ed(5, "new"), unrelated=study(8))
        self.assertTrue(x.any_ed)
        self.assertEqual(x.category, "other_latest")
        self.assertEqual(self.score(emergency=ed(6, "old")).category, "other_latest")

    def test_ed_evidence_must_agree(self):
        bad = ed(7, "new")
        bad["registration_hadm_ids"] = "old"
        with self.assertRaises(RuntimeError):
            self.score(bad=bad)

    def test_tied_or_multitime_latest_is_unresolved(self):
        self.assertEqual(self.score(x=study(7), y=study(7)).category, "unresolved_latest")
        self.assertEqual(self.score(x=study(4, last=7)).category, "unresolved_latest")

    def test_boundary_and_missing_cannot_be_clear(self):
        missing = study(3)
        missing["missing_image_times"] = "1"
        for x in [missing, study(2), study(10), study(1, last=3), study(9, last=11)]:
            self.assertEqual(self.score(x=x).category, "uncertain_boundary")

    def test_inclusive_quantiles_and_one_row(self):
        self.assertEqual(distribution([1, 2, 3, 4]), dict(n=4, q1=1.75, median=2.5, q3=3.25))
        self.assertEqual(distribution([2])["q3"], 2)
        self.assertIsNone(distribution([]))

    def test_counts_distinguish_patients_from_pairs(self):
        no = Interval("no_other_study", False)
        yes = Interval("no_other_study", True)
        res = report([[no, yes, yes], [yes], [no]])
        self.assertEqual(res["first_pair_per_patient"]["clear_shared_frontal"], 1)
        self.assertEqual(res["all_pairs"]["clear_shared_frontal"], 3)
        self.assertEqual(res["unique_patients_with_qualifying_pair"], 2)
        self.assertEqual(res["additional_patients_beyond_first_pair"], 1)

    def test_first_qualifying_pair_and_private_export(self):
        seq = "abcd"
        records = {"toy": {k: study(2 + i * 4, k.upper()) for i, k in enumerate(seq)}}
        views = {("toy", k): {"PA" if k == "a" else "AP"} for k in seq}
        pairs = [
            dict(
                split="train",
                subject_id="toy",
                prior_last_study_id=a,
                current_first_study_id=b,
                prior_hadm_id=a.upper(),
                current_hadm_id=b.upper(),
                time_tie="0",
                first_pair_for_patient=str(int(a == "a")),
            )
            for a, b in zip(seq, seq[1:])
        ]
        groups, selected = by_person(pairs, records, views)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["prior_last_study_id"], "b")
        self.assertEqual(selected[0]["shared_frontal"], "AP")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "private"
            save_private(dest, root / "inputs", None, report(groups), selected)
            with (dest / "review_candidates_train.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["current_first_study_id"], "c")
            with self.assertRaises(ValueError):
                save_private(dest, root / "inputs", None, report(groups), selected)
        pairs[0]["split"] = "test"
        with self.assertRaises(RuntimeError):
            by_person(pairs, records, views)


if __name__ == "__main__":
    unittest.main(verbosity=2)
