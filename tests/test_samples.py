"""원본 zip과 발표용 표, 경로별 CSV가 서로 맞는지 검사합니다."""
import csv
import unittest

import numpy as np

from els import reference as ref
from scripts import rebuild_samples as rebuild


class TestSamples(unittest.TestCase):
    def test_shocks(self):
        a = rebuild.banks()
        self.assertEqual(set(a), {"original", "repeat"})
        np.testing.assert_array_equal(ref.shocks("combined"), np.concatenate(list(a.values())))
        with self.assertRaises(ValueError):
            ref.shocks("undefined")

    def test_prices(self):
        for i in ref.ISSUES:
            with np.load(ref.sample_root("repeat") / "markets" / f"{i}_repeat.npz",
                         allow_pickle=False) as z:
                self.assertEqual(z["spot"].shape, (1000, len(z["dates"]), 3))
                self.assertEqual(len(z["asset_order"]), 3)
                self.assertTrue(np.all(z["spot"][:, 0] == 100))
                self.assertTrue(np.all(z["spot"] > 0))
                for field in rebuild.EVENTS:
                    np.testing.assert_allclose(z[field], ref.ledger(i, "none", "repeat")[field],
                                               rtol=0, atol=2e-10)

    def test_slide_sources(self):
        folder = ref.ROOT / "results" / "samples"
        def rows(p):
            with p.open(encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f))
        cohorts = {"prev": "original", "final": "repeat", "combined": "combined"}
        metrics = {(a["issue"], a["sample"], a["strategy"]): a
                   for a in rows(folder / "strategies.csv")}
        paths = {(a["issue"], a["sample"], a["path_id"]): a
                 for a in rows(folder / "paths.csv")}
        self.assertEqual((len(metrics), len(paths)), (216, 16000))
        published = rows(folder / "presentation" / "metrics.csv")
        source = rows(folder / "presentation" / "pnl.csv")
        self.assertEqual((len(published), len(source)), (72, 16000))
        for row in published:
            match = metrics[row["회차"], cohorts[row["표본"]], row["strategy"]]
            for k in list(row)[7:]:
                self.assertEqual(float(match[k]), float(row[k]))
        for row in source:
            match = paths[row["issue"], cohorts[row["sample"]], row["path_id"]]
            self.assertEqual(int(match["combined_id"]),
                             int(row["path_id"]) + (1000 if row["sample"] == "final" else 0))
            for k in list(row)[3:]:
                self.assertEqual(float(match[k]), float(row[k]))
