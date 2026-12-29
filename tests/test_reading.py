"""실습 노트의 오프라인 링크와 코드·출력이 배포 과정에서 빠지지 않았는지 확인한다."""
import json
from pathlib import Path
import re
import unittest
from html import unescape

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "notebooks"


class TestReading(unittest.TestCase):
    def test_home_opens_html(self):
        home = (ROOT / "START_HERE.html").read_text(encoding="utf-8")
        pages = sorted(NOTES.glob("*.ipynb"))
        self.assertEqual(len(pages), 12)
        for book in pages:
            self.assertIn(f'href="notebooks/{book.stem}.html"', home)
        self.assertNotIn('.ipynb"', home)

    def test_code_cells_and_light_theme(self):
        for book in NOTES.glob("*.ipynb"):
            with self.subTest(book=book.stem):
                page = book.with_suffix(".html").read_text(encoding="utf-8")
                self.assertIn('name="color-scheme" content="only light"', page)
                self.assertIn(f'href="{book.name}" download', page)
                self.assertNotIn("<script", page)
                self.assertNotIn("MATHRENDER", page)
                for target in re.findall('href="([^"]+)"', page):
                    self.assertTrue((NOTES / target.split("#")[0]).is_file(), target)
                cells = json.loads(book.read_text(encoding="utf-8"))["cells"]
                sources = ["".join(c["source"]).strip() for c in cells if c["cell_type"] == "code"]
                rendered = re.findall(r'<pre class="python"><code>(.*?)</code>', page, re.S)
                actual = [unescape(re.sub(r"<[^>]+>", "", code)).strip() for code in rendered]
                self.assertEqual(actual, sources)
                self.assertEqual(page.count('class="output"'), sum(bool(c.get("outputs")) for c in cells))

    def test_performance_figure(self):
        page = (NOTES / "11_performance_evaluation.html").read_text(encoding="utf-8")
        self.assertIn("data:image/png;base64,", page)
        self.assertIn('href="../results/reference/index.html"', page)
        self.assertIn("40개 구간", page)
