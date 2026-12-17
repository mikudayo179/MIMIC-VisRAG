"""Synthetic unit tests only. No medical input and no artificial human verdicts."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from metrics import distribution, pair_diagnostics, rank_credit, total, uncertainty
from sample import chain, choose, clean_report, key


class Ranking(unittest.TestCase):
    def test_expected_reciprocal_and_recall(self):
        r = total([np.eye(2), np.eye(3), np.eye(4)])
        self.assertEqual(r["top1"], 1)
        self.assertAlmostEqual(r["random_top1"], 3 / 9)
        self.assertAlmostEqual(r["random_mrr"], (1.5 + 11 / 6 + 25 / 12) / 9)
        self.assertAlmostEqual(r["random_recall2"], 4 / 7)
        self.assertEqual(r["recall2_n"], 7)

    def test_wrong(self):
        s = np.array([[0.0, 1.0], [1.0, 0.0]])
        r = total([s])
        self.assertEqual(r["top1"], 0)
        self.assertEqual(r["mrr"], 0.5)
        self.assertIsNone(r["recall2"])
        self.assertEqual(pair_diagnostics([s])["both_wrong"], 1)

    def test_tied(self):
        r = total([np.ones((3, 3))])
        self.assertAlmostEqual(r["top1"], 1 / 3)
        self.assertAlmostEqual(r["mrr"], r["random_mrr"])
        self.assertAlmostEqual(r["recall2"], 2 / 3)
        r = rank_credit(np.array([[0.7, 0.7, 0.8], [0.1, 0.3, 0.2], [0.8, 0.7, 0.7]]))
        np.testing.assert_array_equal(r[0], [0, 0.5, 0.5])

    def test_collapse(self):
        s = np.array([[0.8, 0.3], [0.7, 0.6]])
        r = pair_diagnostics([s])
        self.assertEqual(r["same_choice"], 1)
        self.assertEqual(r["results"]["top1"], 0.5)
        self.assertEqual(r["one_to_one_correct"], 1)
        self.assertEqual(distribution([s])["earlier_errors"], 1)
        self.assertEqual(uncertainty([s], 1, 100)["p_upper"], 1.0)

    def test_order(self):
        rng = np.random.default_rng(12)
        s = rng.standard_normal((4, 4))
        ix = rng.permutation(4)
        np.testing.assert_allclose(rank_credit(s)[ix], rank_credit(s[ix][:, ix]))

    def test_reject(self):
        for s in (np.ones((1, 1)), np.eye(2, 3), np.diag([1.0, np.nan])):
            with self.assertRaises(ValueError):
                rank_credit(s)

    def test_patient_bootstrap(self):
        bb = [np.eye(2), 1 - np.eye(2), np.eye(4)]
        u = uncertainty(bb, 1217, 300)
        self.assertEqual(u, uncertainty(bb, 1217, 300))
        self.assertAlmostEqual(u["null_expected_top1"], 3 / 8)
        self.assertNotEqual(total(bb)["person_top1"], total(bb)["top1"])


class Sampling(unittest.TestCase):
    def test_query(self):
        raw = "HISTORY: hidden. COMPARISON: 10/25/2020. FINDINGS: A blue train was at station 7 on April 5, 2019. TECHNIQUE: outside. IMPRESSION: No red paint is visible now. MRN 12345678 is present."
        q, why = clean_report(raw)
        self.assertEqual(why, "ok")
        self.assertIn("No red paint", q)
        self.assertNotRegex(q, r"April|outside|hidden|MRN|\d|/|COMPARISON")

    def test_template(self):
        self.assertEqual(key("ABC, not def."), key("abc NOT def"))
        for raw in [
            "",
            "HISTORY: ...",
            "IMPRESSION: No.",
            "FINDINGS: The wrong patient was here at noon.",
            "FINDINGS: use p12345678/s99999999.jpg or call the helpdesk.",
        ]:
            self.assertFalse(clean_report(raw)[0])

    def test_contiguous(self):
        def row(a, b):
            return {
                "prior_hadm_id": a,
                "current_hadm_id": b,
                "prior_last_study_id": a + "last",
                "current_first_study_id": b + "first",
                "first_pair_for_patient": str(int(a == "a")),
            }

        self.assertEqual(
            chain([row("a", "b"), row("b", "c"), row("x", "y")]),
            [("a", "alast"), ("b", "bfirst"), ("c", "cfirst")],
        )

    def test_reproducible(self):
        groups = {k: [str(k) + "-" + str(j) for j in range(80)] for k in (2, 3, 4)}
        picks = choose(groups)
        self.assertEqual(len(set(picks)), 100)
        self.assertEqual(choose(groups, 2), picks[:20])
        self.assertEqual(
            [sum(x.startswith(str(j)) for x in picks) for j in (2, 3, 4)], [50, 30, 20]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
