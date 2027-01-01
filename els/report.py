"""동일한 시장 경로에 대한 전략별 손익과 꼬리손실을 오프라인에서 비교한다.

    from els import report, reference
    books = {k: reference.ledger("11690", k) for k in ("none", "ens", "weighted")}
    html = report.make(books, "results/example", title="한국투자증권 11690회")

python -m els.report 명령은 대표 8개 상품의 기존·신규·누적 원장으로 세 보고서를 만든다.
새 평가 결과는 별도 폴더에서 make로 작성한다. 입력 손익은 액면 100당 발행일 가치다.
"""
import argparse
import base64
import csv
import io
import math
from html import escape
from pathlib import Path

import numpy as np

from .metrics import atomic, metrics, read, tail_mean

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("path_id", "redemption_day", "redemption_worst", "event_code", "payout", "ki_hit",
            "discounted_pnl", "discounted_fees", "turnover", "max_holding")
LABELS = {"none": "무헤지", "ens": "Residual DH 앙상블", "weighted": "Weighted BGDH"}
# 발표자료와 같은 색을 유지한다. 사용자가 전략을 다른 순서로 넘겨도 색은 같다.
COLORS = {"none": "#718399", "ens": "#7CB5E9", "weighted": "#FFB16D"}
EXTRA_COLORS = ("#088475", "#8748a2", "#bc3959", "#717426")
PNL_WINDOW = (-3., 2.)
N_BINS = 40
HEADERS = (("mse", "HE-MSE ↓"), ("he_cvar99", "HE-CVaR99 ↓"), ("joint", "공동 점수 ↓"),
           ("rho", "ρ ↓"), ("mean", "평균 손익"), ("std", "표준편차"),
           ("avg_fees", "평균 비용"), ("max_holding", "최대 |보유량|"))
FAMILIES = {"step_ki": "스텝다운 KI", "step_no": "스텝다운 노KI",
            "liz_ki": "리자드 KI", "liz_no": "리자드 노KI"}
SAMPLES = {"original": "기존 1,000경로", "repeat": "신규 1,000경로", "combined": "누적 2,000경로"}


def _align(books):
    """혼합 비교 방지. 경로 번호뿐 아니라 상환일·지급액·KI 이력까지 대조한다."""
    if not books:
        raise ValueError("표시할 전략 원장이 없습니다.")
    aligned = {}
    for key, book in books.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("전략 이름을 입력하세요.")
        if not set(REQUIRED).issubset(book):
            raise ValueError(f"{key} 원장 누락 항목 {sorted(set(REQUIRED)-set(book))}")
        data = {k: np.asarray(book[k]) for k in REQUIRED}
        ids = data["path_id"]
        if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu":
            raise ValueError("각 행의 정수 경로 번호 path_id가 필요합니다.")
        if any(v.shape != ids.shape or not np.isfinite(v).all() for v in data.values()):
            raise ValueError("원장 값이 유한한 동일 길이 벡터인지 확인하세요.")
        order = np.argsort(ids)
        if np.any(ids[order][1:] == ids[order][:-1]):
            raise ValueError("중복된 경로 번호입니다.")
        data = {k: v[order] for k, v in data.items()}
        if aligned:
            for field in REQUIRED[:6]:
                left, right = ref[field], data[field]
                if field in ("redemption_worst", "payout"):
                    same = np.allclose(left, right, rtol=1.e-11, atol=2.e-10) if left.shape == right.shape else False
                else:
                    same = np.array_equal(left, right)
                if not same:
                    raise ValueError(f"{key}의 {field}가 기준 원장과 다릅니다. 같은 경로를 사용하세요.")
        else:
            ref = data
        aligned[key] = data
    return aligned


def _span(values):
    """모든 전략의 최솟값과 최댓값에 여백을 더해 전체 범위를 정한다."""
    lo, hi = min(v.min() for v in values), max(v.max() for v in values)
    if hi == lo:
        return lo-.5, hi+.5
    pad = 0.025 * (hi-lo)
    return lo-pad, hi+pad


def _axis(xlim, ylim, xlabel, ylabel, label, *, xticks=None, yticks=None):
    """SVG 축과 데이터 좌표 변환을 함께 만든다. 외부 글꼴이나 자바스크립트는 쓰지 않는다."""
    def x(v):
        return 69. + 544. * (v-xlim[0]) / (xlim[1]-xlim[0])

    def y(v):
        return 248. - 228. * (v-ylim[0]) / (ylim[1]-ylim[0])

    lines = [f'<svg viewBox="0 0 650 310" role="img" aria-label="{escape(label)}">',
             '<path d="M69 20V248H613" fill="none" stroke="#b6c9dd"/>']
    for v in (np.linspace(*ylim, 5) if yticks is None else yticks):
        yy = y(v)
        lines += [f'<line x1="69" x2="613" y1="{yy}" y2="{yy}"/>',
                  f'<text x="59" y="{yy+4}" text-anchor="end">{v:.4g}</text>']
    for v in (np.linspace(*xlim, 6) if xticks is None else xticks):
        lines.append(f'<text x="{x(v):.1f}" y="270" text-anchor="middle">{v:.4g}</text>')
    lines += [f'<text x="340" y="298" text-anchor="middle">{xlabel}</text>',
              f'<text transform="translate(16,135) rotate(-90)" text-anchor="middle">{ylabel}</text>']
    return lines, x, y


def _dist(series, colors, bounds):
    """공통 경계로 경로 수를 센 뒤 각 구간 안에 전략별 막대를 나란히 둔다."""
    bins = np.linspace(*bounds, N_BINS + 1)
    heights = {k: np.histogram(v, bins=bins)[0] for k, v in series.items()}
    top = max(4, 4 * math.ceil(1.09 * max(h.max() for h in heights.values()) / 4))
    lines, x, y = _axis(bounds, (0, top), "할인 PnL", "경로 수", "할인 손익 분포")
    if bounds[0] <= 0 <= bounds[1]:
        lines.append(f'<line class="zero" x1="{x(0):.2f}" x2="{x(0):.2f}" y1="20" y2="248"/>')
    # 각 막대의 좌우에 4%씩 간격을 두어 겹치는 구간에서도 두 전략을 구별한다.
    slot = (x(bounds[1]) - x(bounds[0])) / N_BINS / len(series)
    for j, (key, h) in enumerate(heights.items()):
        lines.append(f'<g fill="{colors[key]}">')
        for a, b, n in zip(bins, bins[1:], h):
            if n:
                left = x(a) + (j + .04) * slot
                tip = escape(f"{LABELS.get(key, key)} · {a:.5g} ~ {b:.5g} · {n:,}경로")
                lines.append(f'<rect x="{left:.3f}" y="{y(n):.3f}" width="{.92*slot:.3f}" '
                             f'height="{y(0)-y(n):.3f}"><title>{tip}</title></rect>')
        lines.append("</g>")
    return "".join(lines) + "</svg>"


def _scatter(books, idx, colors, *, reference_axes=False):
    # 최종 상환 시 관측값을 쓴다. 조기상환한 경로를 만기까지 임의 연장하지 않는다.
    xx = next(iter(books.values()))["redemption_worst"] * 100
    yy = [b["discounted_pnl"] for b in books.values()]
    xlim, ylim = _span([xx]), _span(yy)
    xticks, yticks = None, None
    # 대표 8종은 발표자료의 두 축을 공유한다. 새 계약은 해당 결과의 전체 범위를 사용한다.
    if reference_axes and xx.min() >= 20 and xx.max() <= 135:
        xlim, xticks = (20, 135), range(20, 131, 20)
    if reference_axes and min(v.min() for v in yy) >= -30 and max(v.max() for v in yy) <= 82:
        ylim, yticks = (-30, 82), range(-20, 81, 20)
    lines, x, y = _axis(xlim, ylim, "상환 평가일 worst-of (%)", "할인 PnL",
                        "상환 평가일 최저 기초자산 비율과 할인 손익", xticks=xticks, yticks=yticks)
    if ylim[0] <= 0 <= ylim[1]:
        lines.append(f'<line class="zero" x1="69" x2="613" y1="{y(0):.2f}" y2="{y(0):.2f}"/>')
    for key, v in zip(books, yy):
        if key == "none":
            lines.append(f'<g fill="none" stroke="{colors[key]}" stroke-opacity=".60" stroke-width=".9">')
        else:
            color = {"ens": "#398ed4", "weighted": "#fa8d32"}.get(key, colors[key])
            alpha = ".45" if key == "weighted" else ".39"
            lines.append(f'<g fill="{color}" fill-opacity="{alpha}">')
        r = 2.1 if key == "weighted" else 2.4
        lines.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="{r}"/>' for a, b in zip(x(xx[idx]), y(v[idx])))
        lines.append("</g>")
    return "".join(lines) + "</svg>"


def _summary(books, title, gamma, lam):
    """성과표와 그림의 범위·표본 수를 같은 식으로 계산한다. 그림 없이도 호출할 수 있다."""
    if not math.isfinite(gamma) or gamma <= 0 or not math.isfinite(lam) or lam < 0:
        raise ValueError("γ는 양수, λ는 비음수여야 하며 두 값 모두 유한해야 합니다.")
    books = _align(books)
    series = {k: b["discounted_pnl"] for k, b in books.items()}
    active = {k: v for k, v in series.items() if k != "none"} or series
    zoom_label = "헤지 전략 확대" if len(active) < len(series) else "중심 확대"
    # 같은 축으로 상품을 비교하되, 다른 계약에서 창이 비면 해당 전략의 범위를 사용한다.
    lo, hi = PNL_WINDOW
    if not any(np.any((lo <= v) & (v <= hi)) for v in active.values()):
        lo, hi = _span(active.values())
        zoom_label = "헤지 전략 범위" if len(active) < len(series) else "전략 범위"
    rows = []
    for key, b in books.items():
        s = metrics(b, gamma)
        score = s["mse"]/7.9 + lam*s["he_cvar99"]/3.49
        rows.append(dict(contract=title, strategy=key, gamma=gamma, lam=lam, **s,
                         joint=score, zoom_low=lo, zoom_high=hi,
                         below=int((series[key] < lo).sum()), above=int((series[key] > hi).sum())))
    return books, rows, series, active, zoom_label


def _panel(books, title, gamma, lam, index, note="", *, reference_axes=False, figures=None):
    books, rows, series, active, zoom_label = _summary(books, title, gamma, lam)
    n = rows[0]["paths"]
    colors = {k: COLORS.get(k, EXTRA_COLORS[j % len(EXTRA_COLORS)]) for j, k in enumerate(books)}
    full = _dist(series, colors, _span(series.values()))
    zoom = _dist(active, colors, (rows[0]["zoom_low"], rows[0]["zoom_high"]))
    # 대규모 원장은 산점도만 동일한 고정 경로 부분집합으로 제한한다.
    idx = (np.arange(n) if n <= 10000 else
           np.sort(np.random.default_rng(20261224).choice(n, 10000, replace=False)))
    scatter = _scatter(books, idx, colors, reference_axes=reference_axes)
    if figures is not None:
        for stem, svg in (("terminal_scatter", scatter), ("pnl_distribution", zoom),
                          ("pnl_distribution_full", full)):
            keys = active if stem == "pnl_distribution" else books
            legend = "".join(
                f'<circle cx="{65+j*195}" cy="325" r="5" fill="{colors[k]}"/>'
                f'<text x="{77+j*195}" y="329">{escape(LABELS.get(k, k))}</text>'
                for j, k in enumerate(keys))
            image = ('<svg xmlns="http://www.w3.org/2000/svg" width="650" height="345" '
                     'viewBox="0 0 650 345"><style>text{font:12px sans-serif;fill:#253643}'
                     'line{stroke:#d6e2ef}.zero{stroke:#7091b5;stroke-dasharray:3 3}</style>'
                     '<rect width="650" height="345" fill="white"/>'
                     + svg.replace('<svg ', '<svg width="650" height="310" ', 1) + legend + '</svg>')
            atomic(figures / (stem + ".svg"), lambda f: f.write(image.encode("utf-8")))
    legend, tails = [], []
    for row in rows:
        key, left, right = row["strategy"], row["below"], row["above"]
        name = escape(LABELS.get(key, key))
        marker = '<i class="hollow"></i>' if key == "none" else f'<i style="background:{colors[key]}"></i>'
        badge = f'<span>{marker}{name}</span>'
        legend.append(badge)
        if key in active:
            tails.append(f"{name} {left:,} / {right:,}")
    headings = "".join(f"<th>{h}</th>" for _, h in HEADERS)
    body = ""
    for badge, row in zip(legend, rows):
        cells = "".join(f"<td>{row[k]:,.4f}</td>" for k, _ in HEADERS)
        body += f'<tr><th scope="row">{badge}</th>{cells}</tr>'
    text = f"""
    <section id="p{index}">
       <h2>{escape(title)}</h2>
       <p class="note">{escape(note)}　전략당 {n:,}경로 · γ {gamma:.5g} · λ {lam:g}</p>
       <div class="wide"><table><thead><tr><th>전략</th>{headings}</tr></thead>
           <tbody>{body}</tbody></table></div>
       <div class="legend">{"".join(legend)}</div>
       <div class="pair">
         <article>
           <h3>PnL terminal scatter</h3>
           <span class="note">전략당 동일한 {len(idx):,}경로 · 점 하나당 한 경로</span>
           {scatter}
           <p>각 경로가 실제로 상환된 평가일의 worst-of를 사용합니다.</p>
         </article>
         <article>
           <h3>PnL distribution</h3>
           <input id="zoom{index}" type="radio" name="x{index}" checked>
           <label for="zoom{index}">{zoom_label}</label>
           <input id="all{index}" type="radio" name="x{index}" class="all">
           <label for="all{index}">모든 전략 · 전체 범위</label>
           <span class="note">{N_BINS}개 구간</span>
           <div class="zoom-view">{zoom}
              <p>확대 범위 밖 경로 수 (왼쪽 / 오른쪽)<br>{" · ".join(tails)}</p></div>
           <div class="full-view">{full}<p>꼬리손익을 포함한 전체 {n:,}경로</p></div>
         </article>
       </div>
    </section>"""
    return text, rows, scatter, zoom


def _figure(name, data, scatter, zoom, sample):
    """웹 보고서에 표시한 두 SVG를 한 이미지로 묶는다. 별도 집계나 외부 테마가 필요 없다."""
    title = escape(f"{name} · {SAMPLES[sample]}")
    by_key = {row["strategy"]: row for row in data}
    tails = "　·　".join(f'{label} {by_key[key]["below"]:,} / {by_key[key]["above"]:,}'
                       for key, label in (("ens", "DH"), ("weighted", "BGDH")))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="450" viewBox="0 0 1300 450"
    role="img" aria-labelledby="title desc">
<title id="title">{title} · 할인 손익 비교</title>
<desc id="desc">왼쪽은 무헤지와 두 헤지 전략의 상환 시점 산점도, 오른쪽은 두 헤지 전략의 손익 분포입니다.</desc>
<style>
text{{font-family:Arial,'Malgun Gothic','Apple SD Gothic Neo',sans-serif;fill:#253643;font-size:17px}}
line{{stroke:#d6e2ef}} .zero{{stroke:#7091b5;stroke-dasharray:3 3}}
.heading{{font-size:22px;fill:#193f6a;font-weight:600}} .note{{fill:#4e647e}}
</style>
<rect width="1300" height="450" fill="#ffffff"/>
<text x="34" y="37" class="heading">{title}</text>
<circle cx="720" cy="31" r="7" fill="white" stroke="{COLORS['none']}" stroke-width="2"/>
<text x="738" y="37">{LABELS['none']}</text>
<circle cx="845" cy="31" r="8" fill="{COLORS['ens']}"/>
<text x="863" y="37">{LABELS['ens']}</text>
<circle cx="1080" cy="31" r="8" fill="{COLORS['weighted']}"/>
<text x="1098" y="37">{LABELS['weighted']}</text>
<line x1="34" y1="56" x2="1266" y2="56"/>
<text x="341" y="91" text-anchor="middle" class="heading">PnL terminal scatter</text>
<text x="991" y="91" text-anchor="middle" class="heading">PnL distribution</text>
<svg x="0" y="98" width="650" height="310">{scatter}</svg>
<svg x="650" y="98" width="650" height="310">{zoom}</svg>
<text x="341" y="430" text-anchor="middle" class="note">전략당 동일한 {data[0]['paths']:,}개 모의경로</text>
<text x="991" y="430" text-anchor="middle" class="note">범위 밖 경로 수 (좌 / 우)　{tails}</text>
</svg>
"""


_STYLE = """
:root{color-scheme:only light}
*{box-sizing:border-box}
body{margin:0;background:#f0f4fa;color:#142946;font:15px/1.55 'Malgun Gothic',sans-serif}
main{max-width:1400px;margin:auto;padding:32px 24px}
header{padding:16px 4px} h1,h2,h3,p{margin:0 0 10px}
h1{font-size:30px;letter-spacing:-1px} h2{font-size:22px} h3{font-size:17px}
section,details{background:white;border:1px solid #dce4f0;border-radius:13px;margin:15px 0;padding:22px}
nav{display:flex;gap:8px;flex-wrap:wrap}
nav.samples{margin:15px 0}
nav.samples a[aria-current]{background:#174c81;color:white;border-color:#174c81;font-weight:700}
.overview{padding:18px 22px;border:1px solid #dce4f0;border-radius:13px;background:white}
.overview h2{font-size:18px}.overview p{margin:12px 0 0;font-size:14px}
a{color:#135387;background:white;padding:5px 12px;border:1px solid #cbdcf0;text-decoration:none;border-radius:6px}
a.download{background:#134c84;color:white;border-color:#134c84}
summary,label{cursor:pointer}summary{font-weight:bold}details p{margin-top:12px}
.wide{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{text-align:right;padding:11px;font-variant-numeric:tabular-nums;border-bottom:1px solid #dae3f0}
th:first-child{text-align:left}thead{background:#edf3f9;color:#364e68;font-size:14px}
tbody td:nth-child(2),tbody td:nth-child(3){font-weight:700;color:#114269}
.legend{display:flex;justify-content:center;gap:18px;flex-wrap:wrap;margin:24px 0 12px;font-size:14px}
i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px}
i.hollow{background:white;border:1.5px solid #718399}
.note,p{color:#4e647e}article p,.note{font-size:13px}
.pair{display:grid;gap:16px;grid-template-columns:repeat(2,minmax(0,1fr))}
article{background:#fff;border:1px solid #dce4ef;border-radius:10px;padding:17px}
article h3{color:#193f6a}
svg{display:block;width:100%;margin-top:8px;background:white}svg line{stroke:#d6e2ef}
svg .zero{stroke:#7091b5;stroke-dasharray:3 3}
svg text{fill:#253643;font:14px Arial,'Malgun Gothic',sans-serif}
input{accent-color:#135387;margin:0 2px 0 0}label{font-size:13px;margin-right:10px}
.full-view,.all:checked~.zoom-view{display:none}.all:checked~.full-view{display:block}
@media(max-width:900px){.pair{grid-template-columns:1fr}main{padding:12px}section{padding:12px}}
@media print{section{break-inside:avoid}nav{display:none}main{padding:0}.wide{overflow:visible}th,td{padding:4px;font-size:11px}}
"""


def _table_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    for row in rows:
        # 사용자 정의 전략명과 계약명이 표 계산 프로그램의 수식으로 실행되지 않도록 한다.
        writer.writerow({k: "'"+v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                         else v for k, v in row.items()})
    return stream.getvalue().encode("utf-8-sig")


def _sample_links(sample):
    # 로컬 파일로 열어도 회차 사이를 오갈 수 있도록 상대 경로만 쓴다.
    root = "" if sample == "original" else "../"
    links = []
    for key, label in SAMPLES.items():
        current = ' aria-current="page"' if key == sample else ''
        target = root + ("" if key == "original" else key+"/") + "index.html"
        links.append(f'<a{current} href="{target}">{label}</a>')
    return '<nav class="samples" aria-label="평가 표본">'+"".join(links)+"</nav>"


def _overview(folder, sample, panels, rows):
    """상품별 CVaR의 평균과 전체 경로의 CVaR를 따로 구한다. 두 값의 모집단이 다르다."""
    summaries = []
    body = ""
    for strategy, label in LABELS.items():
        records = [r for r in rows if r["strategy"] == strategy]
        pnl = np.concatenate([books[strategy]["discounted_pnl"] for books, *_ in panels])
        n = records[0]["paths"]
        average = float(np.mean([r["he_cvar99"] for r in records]))
        pooled = tail_mean(np.sort(-pnl)[::-1], .01)
        mse = float(np.square(pnl).mean())
        summaries.append(dict(sample=sample, strategy=strategy, products=len(records),
                              paths_per_product=n, pooled_paths=len(pnl), mse=mse,
                              mean_product_cvar99=average, pooled_cvar99=pooled))
        body += (f'<tr><th scope="row">{label}</th><td>{mse:.4f}</td>'
                 f'<td>{average:.4f}</td><td>{pooled:.4f}</td></tr>')
    table = _table_bytes(summaries)
    atomic(folder/"aggregate.csv", lambda f: f.write(table))
    encoded = base64.b64encode(table).decode()
    return f"""
    <aside class="overview"><h2>8개 상품 요약 · {SAMPLES[sample]}</h2>
    <div class="wide"><table><thead><tr><th>전략</th><th>HE-MSE ($²)</th>
    <th>상품별 CVaR99 평균 ($)</th><th>전체 경로 CVaR99 ($)</th></tr></thead>
    <tbody>{body}</tbody></table></div>
    <p>상품별 CVaR99는 상품마다 손실이 가장 큰 {n//100}경로를 평균합니다. 이 값을 8종에서 동일한 비중으로 평균한 결과와
    {len(pnl):,}개 손익을 한데 모아 가장 큰 손실 {len(pnl)//100}개로 다시 구한 결과를 구분했습니다.
    각 상품의 경로 수가 같아 HE-MSE는 두 집계가 같습니다.</p>
    <p><a download="aggregate.csv" href="data:text/csv;base64,{encoded}">8종 요약 CSV</a></p></aside>"""


def _write(folder, title, subtitle, panels, *, sample=None, figures=None, write_csv=True):
    folder = Path(folder)
    rows, content, links = [], [], []
    for i, (books, name, gamma, lam, note, issue) in enumerate(panels):
        html, data, scatter, zoom = _panel(books, name, gamma, lam, i, note, reference_axes=bool(issue),
                                           figures=figures)
        rows.extend(data)
        content.append(html)
        if issue:
            links.append(f'<a href="#p{i}">{escape(issue)}회</a>')
            image = _figure(name, data, scatter, zoom, sample).encode("utf-8")
            atomic(folder/"figures"/f"{issue}.svg", lambda f: f.write(image))
    table = _table_bytes(rows)
    payload = base64.b64encode(table).decode()
    switch = _sample_links(sample) if sample else ""
    overview = _overview(folder, sample, panels, rows) if sample else ""
    description = ("1,000경로에서 10개, 2,000경로에서 20개 손실을 사용합니다."
                   if sample else "1,000경로라면 10경로에 해당합니다.")
    doc = f"""<!doctype html><html lang="ko"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <meta name="color-scheme" content="light">
    <title>{escape(title)}</title><style>{_STYLE}</style></head>
    <body><main>
    <header><h1>{escape(title)}</h1><p>{escape(subtitle)}</p>{switch}
    <nav><a class="download" download="summary.csv" href="data:text/csv;base64,{payload}">성과표 CSV</a>
    {"".join(links)}</nav></header>{overview}
    <details><summary>지표와 그림 읽는 방법</summary>
    <p>모든 금액은 액면 100당 발행일 현재가치입니다. 손익에는 초기 프리미엄과 거래비용이 포함됩니다.
    헤징 오차는 손익의 반대 부호입니다. HE-MSE는 오차 제곱의 평균이며 HE-CVaR99는 가장 큰 손실 1%의
    평균입니다. {description} ρ는 지수 위험 측도입니다.</p>
    <p>공동 점수는 HE-MSE / 7.9 + λ × HE-CVaR99 / 3.49입니다. 각 지표는 작을수록 좋습니다.
    최대 |보유량|은 모든 시점과 자산에 걸쳐 관측한 보유 수량 절댓값의 최댓값입니다.</p>
    <p>확대 분포는 할인 PnL {PNL_WINDOW[0]:g}부터 {PNL_WINDOW[1]:g}까지를 {N_BINS}개 구간으로 나누어
    전략별 경로 수를 나란히 표시합니다. 이 구간에 해당하는 경로가 하나도 없으면 축을 자동으로 조정합니다.
    무헤지의 큰 손익이 그래프를 압축하지 않도록 무헤지와 헤지 전략이 함께 있으면 확대에서만 무헤지를 숨깁니다.
    전체 범위로 바꾸면 꼬리까지 확인할 수 있습니다. 두 그림은 전략별로 축을 공유합니다.
    점 하나는 한 경로입니다. 산점도만 최대 10,000개 경로를 고정 추출하고,
    성과표와 전체 분포에는 모든 경로를 반영합니다.</p></details>
{"".join(content)}</main></body></html>"""
    if write_csv:
        atomic(folder/"summary.csv", lambda f: f.write(table))
    atomic(folder/"index.html", lambda f: f.write(doc.encode("utf-8")))
    return folder/"index.html"


def make(books, folder, *, gamma=1., lam=1.15, title="ELS", figures=None, write_csv=True):
    """한 상품의 원장을 나란히 표시한다. 독립 실행 가능한 HTML을 저장하고 그 경로를 반환한다.

    books는 전략명을 키로 하고 REQUIRED의 항목을 갖는 1차원 배열 사전을 값으로 한다.
    전략마다 같은 시장 난수를 사용해야 한다. 경로 번호가 뒤섞이면 정렬하며 계약 결과가
    다르면 화면을 생성하지 않는다. γ와 λ는 해당 실험의 설정값으로 입력한다.
    """
    return _write(folder, title, "같은 시장 경로에서 정책별 할인 손익을 비교합니다.",
                  [(books, title, gamma, lam, "", "")], figures=figures, write_csv=write_csv)


def _reference_panels(sample):
    """두 회차는 같은 계약과 동결 정책으로 별도 평가했다. 누적 지표는 연결한 손익에서 구한다."""
    from . import reference
    terms = read(reference.REF/"issuance.json")["issues"]
    panels = []
    for issue in reference.ISSUES:
        t = terms[issue]
        name = f'{t["issuer"]} {issue}회 · {FAMILIES[t["family"]]}'
        rec = read(reference.REF/"ledger"/f"{issue}_weighted_final.json")
        if sample != "original":
            fresh = read(reference.sample_root("repeat")/"ledger"/f"{issue}_weighted_final.json")
            same = ("issue", "arm", "identity", "parent_sha", "threshold_sha", "u", "gate_u",
                    "gamma", "paths", "inner", "gate_inner")
            if not all(rec[k] == fresh[k] for k in same) or rec["shock_stream"] == fresh["shock_stream"]:
                raise ValueError(f"{issue}의 두 회차 설정이나 신규 시장 난수를 확인하세요.")
            rec = fresh
        identity = rec["identity"]
        note = (f'발행일 {t["issue_date"]} · 초기 프리미엄 {identity["premium"]:.5f} · '
                f'편도 {identity["fee"]*10000:g}bp')
        books = {k: reference.ledger(issue, k, sample=sample) for k in LABELS}
        expected = 2000 if sample == "combined" else 1000
        if any(len(book["discounted_pnl"]) != expected for book in books.values()):
            raise ValueError(f"{issue} {sample} 경로 수가 {expected}개와 다릅니다.")
        # 저장 원장의 identity.lam은 MSE에 직접 더하는 CVaR의 계수다.
        # 정규화 공동 점수의 λ를 복원하고, 기존 결과와 동일한지도 확인한다.
        lam = identity["lam"] * 3.49 / 7.9
        score = rec["metrics"]["mse"]/7.9 + lam*rec["metrics"]["he_cvar99"]/3.49
        if not math.isclose(score, rec["metrics"]["joint"], rel_tol=1.e-12):
            raise ValueError(f"{issue}의 저장 공동 점수와 가중치가 일치하지 않습니다.")
        panels.append((books, name, rec["gamma"], lam, note, issue))
    return panels


def _gallery(folder, panels):
    """GitHub에도 같은 수치와 그림을 표시한다. HTML과 마찬가지로 회차를 구분한다."""
    lines = [
        "# 대표 ELS 8종의 할인 손익", "",
        "실제 발행 약관과 발행 시점의 시장 모수를 사용한 3년 모의실험입니다. "
        "두 회차에서 같은 동결 모델과 교정 설정을 사용하고 시장 난수를 달리했습니다. "
        "손익에는 액면 100당 초기 프리미엄과 거래비용이 반영됩니다.", "",
        "## Weighted BGDH의 8종 요약", "",
        "|상품별 표본과 그림|HE-MSE ($²)|상품별 CVaR99 평균 ($)|전체 경로 CVaR99 ($)|CSV|",
        "|---|---:|---:|---:|---|",
    ]
    for sample, label in SAMPLES.items():
        sub = "" if sample == "original" else sample+"/"
        with (folder/sub/"aggregate.csv").open(encoding="utf-8-sig") as f:
            row = next(r for r in csv.DictReader(f) if r["strategy"] == "weighted")
        values = "|".join(f"{float(row[key]):.4f}" for key in ("mse", "mean_product_cvar99", "pooled_cvar99"))
        lines.append(f"|[{label}](#{sample})|{values}|[상품별]({sub}summary.csv) · [8종]({sub}aggregate.csv)|")
    lines += [
        "",
        "누적 성과는 상품별 두 회차의 손익을 연결한 뒤 다시 계산했습니다. "
        "상품별 CVaR99 평균은 각 상품의 손실 상위 20경로 평균을 8종에 걸쳐 평균한 값입니다. "
        "전체 경로 CVaR99는 16,000개 손익 중 손실이 가장 큰 160개를 평균한 값입니다.", "",
        "**산점도**의 가로축은 상환 평가일에 최초 가격 대비 비율이 가장 낮은 자산의 비율입니다. "
        "왼쪽에는 무헤지와 두 헤지 전략의 모든 경로가 표시됩니다. "
        "오른쪽 **분포도**는 두 헤지 전략의 할인 손익을 −3부터 +2까지 40개 구간으로 비교합니다. "
        "그림 아래에 구간 밖 경로 수도 표시했습니다.", "",
        "ZIP을 모두 푼 후 `results/reference/index.html`을 브라우저로 열고 표본을 선택하세요. "
        "**모든 전략 · 전체 범위**로 바꾸면 무헤지와 꼬리손익까지 볼 수 있습니다. "
        "GPU 없이 프로젝트 최상위에서 `python -B -m els.report`를 실행하면 "
        "저장 원장으로 HTML 3개, CSV 6개와 SVG 24장을 다시 만듭니다.",
    ]
    for sample, label in SAMPLES.items():
        sub = "" if sample == "original" else sample+"/"
        lines.extend(["", f'<a id="{sample}"></a>', "", f"## {label}", "",
                      f"[상품별 CSV]({sub}summary.csv) · [8종 요약 CSV]({sub}aggregate.csv) · "
                      "[기존](#original) · [신규](#repeat) · [누적](#combined)"])
        for _, name, _, _, _, issue in panels:
            lines.extend(["", f"![{name} · {label}]({sub}figures/{issue}.svg)"])
    doc = ("\n".join(lines)+"\n").encode("utf-8")
    atomic(folder/"README.md", lambda f: f.write(doc))


def references(folder=ROOT/"results"/"reference"):
    """기존 1,000경로, 신규 1,000경로, 누적 2,000경로의 HTML·CSV·SVG를 각각 만든다."""
    folder = Path(folder)
    for sample, label in SAMPLES.items():
        dst = folder if sample == "original" else folder/sample
        subtitle = {"original": "첫 회차의 기준 결과입니다.",
                    "repeat": "같은 계약과 동결 모델을 사용하고 기존과 다른 시장 난수로 평가한 회차입니다.",
                    "combined": "두 회차의 경로별 손익을 연결해 모든 지표를 다시 계산했습니다."}[sample]
        panels = _reference_panels(sample)
        _write(dst, f"대표 ELS 8종 · {label}",
               "실제 약관에 따른 3년 모의실험입니다. "+subtitle+" 저장된 원장에서 집계합니다.",
               panels, sample=sample)
    _gallery(folder, panels)
    return folder/"index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="저장 원장으로 대표 8개 상품의 기존·신규·누적 성과표와 그림을 출력합니다.")
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"reference")
    print(references(parser.parse_args().output))
