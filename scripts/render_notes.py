"""저장된 실습 셀과 출력을 읽기 전용 HTML로 묶는다. 네트워크나 커널은 사용하지 않는다."""
from base64 import b64decode, b64encode
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re

from bs4 import BeautifulSoup
from matplotlib import rc_context
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
import mistune
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

NOTES = Path(__file__).resolve().parents[1] / "notebooks"
MARKDOWN = mistune.create_markdown(escape=True, plugins=["table"])
CODE = HtmlFormatter(nowrap=True, style="default")
STYLE = """
:root{color-scheme:only light;--ink:#152b41;--blue:#005ca8;--line:#dce6ee}
*{box-sizing:border-box}
html,body{background:#fff;color:var(--ink);margin:0}
body{font:16px/1.78 'Segoe UI','Malgun Gothic',sans-serif;word-break:keep-all;overflow-wrap:anywhere}
main,nav,footer{max-width:990px;margin:0 auto;padding:0 30px}
nav,footer{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;font-size:14px}
nav{margin-top:26px;border-bottom:1px solid var(--line);padding-bottom:18px}
footer{margin:50px auto 32px;border-top:1px solid var(--line);padding-top:20px}
a{color:var(--blue);text-underline-offset:.23em;text-decoration-thickness:1px}
nav a,footer a{font-weight:600;text-decoration:none}
a:hover,a:focus-visible{text-decoration:underline}
.counter,.label{font-size:13px;color:#47627a;font-weight:600;letter-spacing:.025em}
h1,h2,h3{line-height:1.4;letter-spacing:-.035em}
h1{font-size:clamp(24px,3.5vw,32px);margin:28px 0 16px}
h2{font-size:22px;margin:38px 0 10px}
p,ul,ol{margin:10px 0}li{margin-bottom:6px}
.notice{color:#395974;font-size:14px;margin-top:20px}
.cell{margin:22px 0;border:1px solid var(--line);border-radius:9px;overflow:hidden}
.input{border-top:3px solid #729fca;background:#f5f9fc}
.label{display:block;padding:10px 17px 0;color:#1c5d94}
.output{border-top:1px solid var(--line);background:white;padding:0 17px 14px;overflow:auto}
.output .label{color:#116853;padding-left:0}
code,pre{font:14px/1.65 Consolas,'Liberation Mono',monospace;tab-size:4}
pre{margin:0;overflow:auto;color:#132f49;white-space:pre;padding:10px 17px 15px}
.output pre{white-space:pre-wrap;padding:8px 0 0;word-break:normal}
p code,li code{background:#edf3f8;padding:2px 4px;border-radius:4px}
.scroll{overflow:auto}table{border-collapse:collapse;font-size:14px;white-space:nowrap;margin:10px 0}
th,td{border-bottom:1px solid var(--line);padding:6px 12px;text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child,.text td,.text th{text-align:left}
thead{background:#eef4f9}tbody tr:hover{background:#f2f9ff}
img.plot{display:block;max-width:100%;height:auto;margin:14px auto 0;background:white}
.eq{vertical-align:middle;max-width:100%;height:auto}
.display{display:block;margin:16px 0;overflow:auto}
@media(max-width:600px){main,nav,footer{padding-left:16px;padding-right:16px}nav{gap:8px}body{font-size:15px}pre{font-size:13px}}
@media print{nav,footer,.notice{display:none}pre{white-space:pre-wrap}h1,h2,.label{break-after:avoid}.cell,img{break-inside:avoid}table{font-size:10px}}
""" + CODE.get_style_defs(".python") + """
.python .c1,.python .c,.python .ch{color:#356358}
.python .mi,.python .mf,.python .o{color:#3d5871}
"""


def markdown(text):
    """수식도 파일 안에 담아 인터넷이 없는 환경에서 같은 모양으로 보여준다."""
    expressions = []

    def formula(match):
        tex = match[2].strip()
        # Matplotlib 수식 문법에서 허용하는 괄호와 글꼴 명령으로 표기한다.
        body = tex.replace(r"\mathbb E", r"\mathbb{E}").replace(r"\Big", "")
        buf = BytesIO()
        with rc_context({"svg.hashsalt": "els-notes", "svg.fonttype": "path"}):
            math_to_image("$"+body+"$", buf, format="svg", color="#142f4c",
                          prop=FontProperties(size=13 if match[1] == "$$" else 12))
        svg = re.sub(rb"<dc:date>.*?</dc:date>", b"", buf.getvalue())
        data = b64encode(svg).decode("ascii")
        image = f'<img class="eq" alt="{escape(tex)}" src="data:image/svg+xml;base64,{data}">'
        expressions.append('<span class="display">'+image+'</span>' if match[1] == "$$" else image)
        return f"MATHRENDER{len(expressions)}END"

    markup = MARKDOWN(re.sub(r"(\${1,2})(.+?)\1", formula, text, flags=re.S))
    for i, expr in enumerate(expressions, 1):
        markup = markup.replace(f"MATHRENDER{i}END", expr)
    return markup.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")


def rendered_output(item):
    """셀 출력 중 표, PNG 또는 일반 텍스트만 허용한다."""
    if item["output_type"] == "error":
        raise ValueError("실행 오류가 있는 노트북입니다.")
    data = item.get("data", {})
    if "image/png" in data:
        png = "".join("".join(data["image/png"]).split())
        if not b64decode(png, validate=True).startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("PNG 출력 확인이 필요합니다.")
        return f'<img class="plot" alt="상환 시점 산점도와 할인 손익 분포" src="data:image/png;base64,{png}">'
    if "text/html" in data:
        table = BeautifulSoup("".join(data["text/html"]), "html.parser").find("table")
        if table:
            table.attrs.clear()
            for tag in table.find_all(True):
                if tag.name not in {"thead", "tbody", "tfoot", "tr", "th", "td"}:
                    raise ValueError(f"예상하지 못한 표 태그 {tag.name}")
                tag.attrs = {k: int(v) for k, v in tag.attrs.items() if k in {"colspan", "rowspan"}}
            return f'<div class="scroll">{table}</div>'
    return "<pre>"+escape("".join(item.get("text", data.get("text/plain", []))).rstrip())+"</pre>"


def page(files, i):
    path = files[i]
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    title = escape("".join(cells[0]["source"]).splitlines()[0].lstrip("# "))
    sections = []
    for cell in cells:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            sections.append('<div class="text">'+markdown(text)+'</div>')
            continue
        if cell["cell_type"] != "code" or not cell["execution_count"]:
            raise ValueError(f"{path.name}의 셀 실행 상태를 확인하세요.")
        code = highlight(text, PythonLexer(), CODE)
        outputs = "".join(rendered_output(o) for o in cell["outputs"])
        if outputs:
            outputs = '<div class="output"><span class="label">실행 결과</span>'+outputs+'</div>'
        sections.append(f'<section class="cell"><div class="input"><span class="label">'
                        f'코드 {cell["execution_count"]}</span><pre class="python"><code>{code}</code></pre>'
                        f'</div>{outputs}</section>')

    start = '<a href="../START_HERE.html#notebooks">실습 목록</a>'
    prev = f'<a href="{files[i-1].stem}.html">← 이전 실습</a>' if i else start
    nxt = (f'<a href="{files[i+1].stem}.html">다음 실습 →</a>' if i+1 < len(files)
           else '<a href="../results/reference/index.html">8개 상품 성과표와 그래프 →</a>')
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="color-scheme" content="only light">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>{title} · SKKU ELS</title><style>{STYLE}</style></head><body>
<nav>{start}<span class="counter">SKKU ELS　·　{i+1} / {len(files)}</span>
<a href="{path.name}" download>실행용 .ipynb 저장 ↓</a></nav>
<main><p class="notice">저장된 코드와 실행 결과를 보여주는 읽기용 화면입니다. 직접 실행하려면 압축을 푼 폴더의
<strong>notebooks/{path.name}</strong> 파일을 Jupyter 또는 VS Code에서 여세요.</p>
{''.join(sections)}</main><footer>{prev}{nxt}</footer></body></html>
"""


if __name__ == "__main__":
    notebooks = sorted(NOTES.glob("*.ipynb"))
    for index, notebook in enumerate(notebooks):
        output = notebook.with_suffix(".html")
        output.write_text(page(notebooks, index), encoding="utf-8", newline="\n")
        print(output.name)
