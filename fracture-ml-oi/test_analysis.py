"""Unit tests requiring no individual-level data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis import delong, report_stability, split, strata
from labels import GROUPS, LABELS


class AnalysisTests(unittest.TestCase):
    def test_domains_and_labels(self):
        self.assertEqual([len(cols) for cols in GROUPS.values()], [2, 7, 54, 20, 59, 25, 72, 77])
        self.assertEqual(set(GROUPS["G"]), set(LABELS))
        for code, term in [
            ("G21", "parkinsonism"),
            ("M85", "bone density"),
            ("F17", "tobacco"),
            ("T51", "alcohol"),
        ]:
            self.assertIn(term, LABELS[code])

    def test_paired_auc(self):
        y = np.array([1, 0, 0, 1, 0, 1])
        p = np.array([0.1, 0.1, 0.5, 0.6, 0.2, 0.9])
        scores = {"G": p, "F": p, "D": 1 - p, "E": p * 0}
        result = delong(y, scores)
        for name, score in scores.items():
            self.assertAlmostEqual(result[name]["estimate"], roc_auc_score(y, score))
        self.assertEqual(result["G-F"], dict(estimate=0, low=0, high=0))
        self.assertAlmostEqual(result["G-D"]["estimate"], 2 * roc_auc_score(y, p) - 1)

    def test_partitions(self):
        a, b = split(pd.Series([0, 1] * 100))
        self.assertEqual(len(set(a) | set(b)), 200)
        self.assertFalse(set(a) & set(b))
        test = pd.DataFrame(dict(age=[65, 74, 75, 84, 85, 90] * 2, sex_code=[0] * 6 + [1] * 6))
        masks = [m for _, _, m in strata(test)][1:]
        self.assertEqual([m.sum() for m in masks], [2] * 6)
        np.testing.assert_array_equal(np.sum(masks, axis=0), 1)

    def test_selection(self):
        vals = pd.DataFrame(0.0, columns=list(LABELS), index=range(100))
        vals.loc[:79, "G21"] = 0.03
        vals.loc[:80, "M85"] = -0.02
        vals["T51"] = np.nan
        vals.loc[0, "T51"] = 0.1
        with TemporaryDirectory() as folder:
            report_stability(vals.mean(), vals.mean(), vals, Path(folder))
            rows = pd.read_csv(Path(folder) / "selection.csv", index_col=0)
            self.assertFalse(rows.loc["G21", "highlight"])
            self.assertTrue(rows.loc["M85", "highlight"])
            self.assertEqual(rows.loc["T51", "estimable"], 1)
            self.assertEqual(rows.loc["T51", "frequency_100"], 0.01)
            self.assertTrue(pd.isna(rows.loc["F17", "median_selected"]))


if __name__ == "__main__":
    unittest.main()
