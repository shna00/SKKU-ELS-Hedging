"""결과표의 경로 정렬, 계산 기준, 독립 배포, 저장 원장과의 일치를 확인한다."""
import base64
import csv
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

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

    def test_zoom_and_full_range_keep_boundary_and_tail_counts(self):
        # 바깥쪽 경로와 두 끝점을 구분한다. 확대 창만 바뀌고 MSE는 모든 경로를 쓴다.
        pnl = np.tile([-4., -3., -1., 2., 3.], 200)
        book = dict(reference.ledger("11690", "ens"), discounted_pnl=pnl)
        with tempfile.TemporaryDirectory() as root:
            path = report.make({"none": book, "ens": book, "weighted": book}, root)
            page = path.read_text(encoding="utf-8")
            self.assertIn('name="color-scheme" content="light"', page)
            self.assertLess(page.index("PnL terminal scatter"), page.index("PnL distribution"))
            scatter, zoom, full = [ET.fromstring(svg) for svg in re.findall(r'<svg .*?</svg>', page)]
            self.assertEqual(len(scatter.findall('.//circle')), 3000)
            self.assertEqual([g.get("fill") for g in zoom.findall("g")], ["#7CB5E9", "#FFB16D"])
            self.assertIsNotNone(zoom.find("line[@class='zero']"))
            self.assertEqual(len(full.findall("g")), 3)
            for panel, total in [(zoom, 600), (full, 1000)]:
                for group in panel.findall("g"):
                    counts = [int(t.text.split()[-1].removesuffix("경로")) for t in group.findall(".//title")]
                    self.assertEqual(sum(counts), total)
            bars = sorted((float(b.get("x")), float(b.get("width"))) for b in zoom.findall('.//rect'))
            self.assertTrue(all(a + w < b for (a, w), (b, _) in zip(bars, bars[1:])))
            with (path.parent / "summary.csv").open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    self.assertEqual((float(row["zoom_low"]), float(row["zoom_high"])), (-3., 2.))
                    self.assertEqual((int(row["below"]), int(row["above"])), (200, 200))
                    self.assertAlmostEqual(float(row["mse"]), np.mean(pnl**2))

    def test_new_product_outside_zoom_window(self):
        book = dict(reference.ledger("11690", "ens"), discounted_pnl=np.full(1000, 12.))
        with tempfile.TemporaryDirectory() as root:
            path = report.make({"새 전략": book}, root)
            with (path.parent / "summary.csv").open(encoding="utf-8-sig") as f:
                row = next(csv.DictReader(f))
            self.assertLess(float(row["zoom_low"]), 12.)
            self.assertGreater(float(row["zoom_high"]), 12.)
            self.assertEqual((int(row["below"]), int(row["above"])), (0, 0))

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
            page = path.read_text(encoding="utf-8")
            self.assertEqual(page.count("<section "), 8)
            figures = path.parent / "figures"
            self.assertEqual({p.stem for p in figures.glob("*.svg")}, set(reference.ISSUES))
            with (path.parent/"summary.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            for issue, panel in zip(reference.ISSUES, page.split("<section ")[1:]):
                # GitHub 갤러리와 오프라인 결과표가 정확히 같은 산점도와 막대를 공유한다.
                image = (figures / f"{issue}.svg").read_text(encoding="utf-8")
                self.assertEqual(ET.fromstring(image).tag, "{http://www.w3.org/2000/svg}svg")
                self.assertIn('fill="#ffffff"', image)
                self.assertNotIn("<script", image)
                scatter, zoom, full = re.findall(r'<svg .*?</svg>', panel)
                self.assertIn(scatter, image)
                self.assertIn(zoom, image)
                self.assertNotIn(full, image)
                for key in ("none", "ens", "weighted"):
                    row, rows = rows[0], rows[1:]
                    self.assertIn(issue, row["contract"])
                    self.assertEqual(key, row["strategy"])
                    self.assertEqual(float(row["lam"]), 1.15)
                    rec = read(reference.REF / "ledger" / f"{issue}_{key}_final.json")
                    for field in ("mse", "he_cvar99", "rho", "joint", "avg_fees", "mean", "std"):
                        self.assertAlmostEqual(float(row[field]), rec["metrics"][field], places=11)

    def test_repeat_and_combined_reports(self):
        # 원본 두 회차를 직접 연결하여 누적 경로 수·MSE·최악 1%를 독립적으로 대조한다.
        with tempfile.TemporaryDirectory() as folder:
            root = report.references(folder).parent
            gallery = (root / "README.md").read_text(encoding="utf-8")
            links = re.findall(r'\]\(([^#)]*)\)', gallery)
            self.assertEqual(len({k for k in links if k.endswith(".svg")}), 24)
            self.assertEqual(len({k for k in links if k.endswith(".csv")}), 6)
            self.assertTrue(all((root / k).is_file() for k in links))
            for sample, n in (("original", 1000), ("repeat", 1000), ("combined", 2000)):
                base = root if sample == "original" else root / sample
                page = (base / "index.html").read_text(encoding="utf-8")
                self.assertEqual(page.count('aria-current="page"'), 1)
                self.assertEqual(page.count("<circle "), 8 * 3 * n)
                links = re.findall('href="([^"]*index.html)"', page)
                self.assertEqual({(base / k).resolve() for k in links},
                                 {(root / k / "index.html").resolve() for k in ("", "repeat", "combined")})
                for csv_name in ("summary.csv", "aggregate.csv"):
                    attachment = re.search(f'download="{csv_name}" href="data:text/csv;base64,([^"]+)"', page)
                    self.assertEqual(base64.b64decode(attachment.group(1)), (base / csv_name).read_bytes())
                with (base / "summary.csv").open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 24)
                all_pnl = {key: [] for key in report.LABELS}
                for issue, panel in zip(reference.ISSUES, page.split("<section ")[1:]):
                    image = (base / "figures" / f"{issue}.svg").read_text(encoding="utf-8")
                    self.assertIn(report.SAMPLES[sample], image)
                    scatter, zoom, full = re.findall(r'<svg .*?</svg>', panel)
                    self.assertIn(scatter, image)
                    self.assertIn(zoom, image)
                    for key in report.LABELS:
                        row = rows.pop(0)
                        series = ("original", "repeat") if sample == "combined" else (sample,)
                        x = np.concatenate([reference.ledger(issue, key, sample=s)["discounted_pnl"]
                                            for s in series])
                        all_pnl[key].append(x)
                        self.assertEqual(int(row["paths"]), n)
                        self.assertAlmostEqual(float(row["mse"]), (x*x).mean(), places=11)
                        self.assertAlmostEqual(float(row["he_cvar99"]), -np.sort(x)[:n//100].mean(), places=11)
                with (base / "aggregate.csv").open(encoding="utf-8-sig") as f:
                    summary = list(csv.DictReader(f))
                self.assertEqual(len(summary), 3)
                for values in summary:
                    x = np.stack(all_pnl[values["strategy"]])
                    avg = -np.sort(x, axis=1)[:, :n//100].mean()
                    pooled = -np.sort(x.ravel())[:x.size//100].mean()
                    self.assertAlmostEqual(float(values["mse"]), (x*x).mean(), places=11)
                    self.assertAlmostEqual(float(values["mean_product_cvar99"]), avg, places=11)
                    self.assertAlmostEqual(float(values["pooled_cvar99"]), pooled, places=11)
