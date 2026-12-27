"""결과표의 경로 정렬, 계산 기준, 독립 배포, 저장 원장과의 일치를 확인한다."""
import base64
import csv
import re
import tempfile
import unittest

import numpy as np

from els import reference, report
from els.metrics import read


class Reports(unittest.TestCase):
    def test_independent_html_and_csv(self):
        book = reference.ledger("11690", "weighted")
        shifted = {k: v[::-1] for k, v in book.items()}
        with tempfile.TemporaryDirectory() as root:
            path = report.make({"A": book, "B": shifted}, root, title="계약 <test>")
            page = path.read_text(encoding="utf-8")
            self.assertIn("계약 &lt;test&gt;", page)
            self.assertNotIn("<script", page)
            self.assertNotIn("https://", page)
            self.assertEqual(page.count("<circle "), 2000)
            attachment = re.search(r'data:text/csv;base64,([^"]+)', page).group(1)
            out = path.parent / "summary.csv"
            self.assertEqual(base64.b64decode(attachment), out.read_bytes())
            with out.open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["mse"], rows[1]["mse"])
            self.assertEqual(rows[0]["he_cvar99"], rows[1]["he_cvar99"])

    def test_reject_unmatched_or_missing_paths(self):
        base = reference.ledger("26900", "ens")
        for key in report.REQUIRED[:6]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as folder:
                wrong = dict(base)
                wrong[key] = base[key].copy()
                wrong[key][0] = (not wrong[key][0]) if key=="ki_hit" else 123456
                with self.assertRaises(ValueError):
                    report.make({"A": base, "B": wrong}, folder)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                report.make({"A": {"discounted_pnl": np.zeros(100)}}, folder)
            with self.assertRaises(ValueError):
                report.make({"A": dict(base, path_id=np.zeros(1000, dtype=int))}, folder)

    def test_all_24_reference_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            path = report.references(folder)
            self.assertEqual(path.read_text(encoding="utf-8").count("<section "), 8)
            with (path.parent/"summary.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            for issue in reference.ISSUES:
                for key in ("none", "ens", "weighted"):
                    row, rows = rows[0], rows[1:]
                    self.assertIn(issue, row["contract"])
                    self.assertEqual(key, row["strategy"])
                    self.assertEqual(float(row["lam"]), 1.15)
                    rec = read(reference.REF / "ledger" / f"{issue}_{key}_final.json")
                    for field in ("mse", "he_cvar99", "rho", "joint", "avg_fees", "mean", "std"):
                        self.assertAlmostEqual(float(row[field]), rec["metrics"][field], places=11)
