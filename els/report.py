"""동일한 시장 경로에 대한 전략별 손익과 꼬리손실을 오프라인에서 비교한다.

    from els import report, reference
    books = {k: reference.ledger("11690", k) for k in ("none", "ens", "weighted")}
    html = report.make(books, "results/example", title="한국투자증권 11690회")

python -m els.report 명령은 저장된 연구 원장으로 대표 8개 사례를 한 파일에 출력한다.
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

from .metrics import atomic, metrics, read

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("path_id", "redemption_day", "redemption_worst", "event_code", "payout", "ki_hit",
            "discounted_pnl", "discounted_fees", "turnover", "max_holding")
LABELS = {"none": "무헤지", "ens": "Residual DH 앙상블", "weighted": "Weighted BGDH"}
COLORS = ("#55637b", "#156cb3", "#db651b", "#088475", "#8748a2", "#bc3959", "#717426")
HEADERS = (("mse", "HE-MSE ↓"), ("he_cvar99", "HE-CVaR99 ↓"), ("joint", "공동 점수 ↓"),
           ("rho", "ρ ↓"), ("mean", "평균 손익"), ("std", "표준편차"),
           ("avg_fees", "평균 비용"), ("max_holding", "최대 |보유량|"))
FAMILIES = {"step_ki": "스텝다운 KI", "step_no": "스텝다운 노KI",
            "liz_ki": "리자드 KI", "liz_no": "리자드 노KI"}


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


def _span(values, *, center=False):
    """전략마다 축을 맞춘다. 확대 범위 밖의 표본도 전체 통계에는 빠짐없이 포함한다."""
    if center:
        # 중앙 구간에서는 소수의 큰 이익 때문에 분포의 봉우리가 뭉치지 않도록 한다.
        q = np.array([np.quantile(v, [.01, .95]) for v in values])
        lo, hi = q[:, 0].min(), q[:, 1].max()
    else:
        lo, hi = min(v.min() for v in values), max(v.max() for v in values)
    if hi == lo:
        return lo-.5, hi+.5
    pad = 0.025 * (hi-lo)
    return lo-pad, hi+pad


def _axis(xlim, ylim, xlabel, ylabel, label):
    """SVG 축과 데이터 좌표 변환을 함께 만든다. 외부 글꼴이나 자바스크립트는 쓰지 않는다."""
    def x(v):
        return 69. + 544. * (v-xlim[0]) / (xlim[1]-xlim[0])

    def y(v):
        return 248. - 228. * (v-ylim[0]) / (ylim[1]-ylim[0])

    lines = [f'<svg viewBox="0 0 650 310" role="img" aria-label="{escape(label)}">']
    for v in np.linspace(*ylim, 5):
        yy = y(v)
        lines += [f'<line x1="69" x2="613" y1="{yy}" y2="{yy}"/>',
                  f'<text x="59" y="{yy+4}" text-anchor="end">{v:.4g}</text>']
    for v in np.linspace(*xlim, 6):
        lines.append(f'<text x="{x(v):.1f}" y="270" text-anchor="middle">{v:.4g}</text>')
    lines += [f'<text x="340" y="298" text-anchor="middle">{xlabel}</text>',
              f'<text transform="translate(16,135) rotate(-90)" text-anchor="middle">{ylabel}</text>']
    return lines, x, y


def _dist(series, center, *, indexes=None):
    """빈별 경로 수를 겹쳐 그린다. 40개 구간의 양 끝은 모든 전략에서 동일하다."""
    indexes = list(range(len(series))) if indexes is None else indexes
    bounds = _span([series[i] for i in indexes], center=center)
    bins = np.linspace(*bounds, 41)
    heights = [np.histogram(series[i], bins=bins)[0] for i in indexes]
    top = max(4, 4*math.ceil(max(h.max() for h in heights)/4))
    lines, x, y = _axis(bounds, (0, top), "Discounted funded PnL", "Paths", "할인 손익 분포")
    for i, h in zip(indexes, heights):
        color = COLORS[i % len(COLORS)]
        d = "M69,248" + "".join(f"V{y(n):.2f}H{x(b):.2f}" for n, b in zip(h, bins[1:]))
        lines.append(f'<path d="{d}V248Z" stroke="{color}" fill="{color}" fill-opacity=".15" '
                     'stroke-width="2" stroke-linejoin="round"/>')
    return "".join(lines) + "</svg>", bounds


def _scatter(books, idx):
    # 최종 상환 시 관측값을 쓴다. 조기상환한 경로를 만기까지 임의 연장하지 않는다.
    xx = next(iter(books.values()))["redemption_worst"] * 100
    yy = [b["discounted_pnl"] for b in books.values()]
    lines, x, y = _axis(_span([xx]), _span(yy), "Worst-of at redemption (%)", "Discounted funded PnL",
                         "상환 평가일 최저 기초자산 비율과 할인 손익")
    for i, v in enumerate(yy):
        color = COLORS[i % len(COLORS)]
        lines.append(f'<g fill="{color}" fill-opacity=".38">')
        lines.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.1"/>' for a, b in zip(x(xx[idx]), y(v[idx])))
        lines.append("</g>")
    return "".join(lines) + "</svg>"


def _panel(books, title, gamma, lam, index, note=""):
    if not math.isfinite(gamma) or gamma <= 0 or not math.isfinite(lam) or lam < 0:
        raise ValueError("γ는 양수, λ는 비음수여야 하며 두 값 모두 유한해야 합니다.")
    books = _align(books)
    n = len(next(iter(books.values()))["path_id"])
    series = [b["discounted_pnl"] for b in books.values()]
    full, _ = _dist(series, False)
    active = [i for i, key in enumerate(books) if key != "none"] or list(range(len(books)))
    zoom, (lo, hi) = _dist(series, True, indexes=active)
    zoom_label = "헤지 전략 확대" if len(active) < len(series) else "중심 확대"
    # 대규모 원장은 산점도만 동일한 고정 경로 부분집합으로 제한한다.
    idx = (np.arange(n) if n <= 10000 else
           np.sort(np.random.default_rng(20261224).choice(n, 10000, replace=False)))
    scatter = _scatter(books, idx)
    rows, legend, tails = [], [], []
    for i, (key, b) in enumerate(books.items()):
        s = metrics(b, gamma)
        score = s["mse"]/7.9 + lam*s["he_cvar99"]/3.49
        left = int((series[i] < lo).sum())
        right = int((series[i] > hi).sum())
        name = escape(LABELS.get(key, key))
        badge = f'<span><i style="background:{COLORS[i % len(COLORS)]}"></i>{name}</span>'
        rows.append(dict(contract=title, strategy=key, gamma=gamma, lam=lam, **s,
                         joint=score, zoom_low=lo, zoom_high=hi, below=left, above=right))
        legend.append(badge)
        if i in active:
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
           <h3>PnL distribution</h3>
           <input id="zoom{index}" type="radio" name="x{index}" checked>
           <label for="zoom{index}">{zoom_label}</label>
           <input id="all{index}" type="radio" name="x{index}" class="all">
           <label for="all{index}">모든 전략 · 전체 범위</label>
           <span class="note">40개 구간</span>
           <div class="zoom-view">{zoom}
              <p>확대 범위 밖 경로 수 (왼쪽 / 오른쪽)<br>{" · ".join(tails)}</p></div>
           <div class="full-view">{full}<p>꼬리손익을 포함한 전체 {n:,}경로</p></div>
         </article>
         <article>
           <h3>PnL terminal scatter</h3>
           <span class="note">전략당 동일한 {len(idx):,}경로 · 추세선 없음</span>
           {scatter}
           <p>각 경로가 실제로 상환된 평가일의 worst-of를 사용합니다.</p>
         </article>
       </div>
    </section>"""
    return text, rows


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f0f4fa;color:#142946;font:15px/1.55 'Malgun Gothic',sans-serif}
main{max-width:1400px;margin:auto;padding:32px 24px}
header{padding:16px 4px} h1,h2,h3,p{margin:0 0 10px}
h1{font-size:30px;letter-spacing:-1px} h2{font-size:22px} h3{font-size:17px}
section,details{background:white;border:1px solid #dce4f0;border-radius:13px;margin:15px 0;padding:22px}
nav{display:flex;gap:8px;flex-wrap:wrap}
a{color:#135387;background:white;padding:5px 12px;border:1px solid #cbdcf0;text-decoration:none;border-radius:6px}
a.download{background:#134c84;color:white;border-color:#134c84}
summary,label{cursor:pointer}summary{font-weight:bold}details p{margin-top:12px}
.wide{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{text-align:right;padding:11px;font-variant-numeric:tabular-nums;border-bottom:1px solid #dae3f0}
th:first-child{text-align:left}thead{background:#edf3f9;color:#364e68;font-size:14px}
tbody td:nth-child(2),tbody td:nth-child(3){font-weight:700;color:#114269}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin:24px 0 12px;font-size:14px}
i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:7px}
.note,p{color:#4e647e}article p,.note{font-size:13px}
.pair{display:grid;gap:16px;grid-template-columns:repeat(2,minmax(0,1fr))}
article{background:#fff;border:1px solid #dce4ef;border-radius:10px;padding:17px}
svg{display:block;width:100%;margin-top:8px}svg line{stroke:#d7e1ec}svg text{fill:#38536a;font:14px Arial,sans-serif}
input{accent-color:#135387;margin:0 2px 0 0}label{font-size:13px;margin-right:10px}
.full-view,.all:checked~.zoom-view{display:none}.all:checked~.full-view{display:block}
@media(max-width:900px){.pair{grid-template-columns:1fr}main{padding:12px}section{padding:12px}}
@media print{section{break-inside:avoid}nav{display:none}main{padding:0}.wide{overflow:visible}th,td{padding:4px;font-size:11px}}
"""


def _write(folder, title, subtitle, panels):
    rows, content, links = [], [], []
    for i, (books, name, gamma, lam, note, short) in enumerate(panels):
        html, data = _panel(books, name, gamma, lam, i, note)
        rows.extend(data)
        content.append(html)
        if short:
            links.append(f'<a href="#p{i}">{escape(short)}</a>')
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    for row in rows:
        # 사용자 정의 전략명과 계약명이 표 계산 프로그램의 수식으로 실행되지 않도록 한다.
        writer.writerow({k: "'"+v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                         else v for k, v in row.items()})
    table = stream.getvalue().encode("utf-8-sig")
    payload = base64.b64encode(table).decode()
    doc = f"""<!doctype html><html lang="ko"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{escape(title)}</title><style>{_STYLE}</style></head>
    <body><main>
    <header><h1>{escape(title)}</h1><p>{escape(subtitle)}</p>
    <nav><a class="download" download="summary.csv" href="data:text/csv;base64,{payload}">성과표 CSV</a>
    {"".join(links)}</nav></header>
    <details><summary>지표와 그림 읽는 방법</summary>
    <p>모든 금액은 액면 100당 발행일 현재가치입니다. 손익에는 초기 프리미엄과 거래비용이 포함됩니다.
    헤징 오차는 손익의 반대 부호입니다. HE-MSE는 오차 제곱의 평균이며 HE-CVaR99는 가장 큰 손실 1%의
    평균입니다. 1,000경로라면 10경로에 해당합니다. ρ는 지수 위험 측도입니다.</p>
    <p>공동 점수는 HE-MSE / 7.9 + λ × HE-CVaR99 / 3.49입니다. 각 지표는 작을수록 좋습니다.
    최대 |보유량|은 모든 시점과 자산에 걸쳐 관측한 보유 수량 절댓값의 최댓값입니다.</p>
    <p>분포 확대는 헤지 전략별 1~95백분위 구간을 모두 포함하고 양쪽에 2.5% 여백을 둡니다.
    무헤지의 큰 손익이 그래프를 압축하지 않도록 무헤지와 헤지 전략이 함께 있으면 확대에서만 무헤지를 숨깁니다.
    전체 범위로 바꾸면 꼬리까지 확인할 수 있습니다. 두 그림은 전략별로 축을 공유합니다.
    점 하나는 한 경로입니다. 산점도만 최대 10,000개 경로를 고정 추출하고,
    성과표와 전체 분포에는 모든 경로를 반영합니다.</p></details>
    {"".join(content)}</main></body></html>"""
    folder = Path(folder)
    atomic(folder/"summary.csv", lambda f: f.write(table))
    atomic(folder/"index.html", lambda f: f.write(doc.encode("utf-8")))
    return folder/"index.html"


def make(books, folder, *, gamma=1., lam=1.15, title="ELS"):
    """한 상품의 원장을 나란히 표시한다. 독립 실행 가능한 HTML을 저장하고 그 경로를 반환한다.

    books는 전략명을 키로 하고 REQUIRED의 항목을 갖는 1차원 배열 사전을 값으로 한다.
    전략마다 같은 시장 난수를 사용해야 한다. 경로 번호가 뒤섞이면 정렬하며 계약 결과가
    다르면 화면을 생성하지 않는다. γ와 λ는 해당 실험의 설정값으로 입력한다.
    """
    return _write(folder, title, "같은 시장 경로에서 정책별 할인 손익을 비교합니다.",
                  [(books, title, gamma, lam, "", "")])


def references(folder=ROOT/"results"/"reference"):
    """8개 상품의 기존 경로별 원장으로만 요약표와 분포를 만든다."""
    from . import reference
    terms = read(reference.REF/"issuance.json")["issues"]
    panels = []
    for issue in reference.ISSUES:
        t = terms[issue]
        name = f'{t["issuer"]} {issue}회 · {FAMILIES[t["family"]]}'
        rec = read(reference.REF/"ledger"/f"{issue}_weighted_final.json")
        identity = rec["identity"]
        note = (f'발행일 {t["issue_date"]} · 초기 프리미엄 {identity["premium"]:.5f} · '
                f'편도 {identity["fee"]*10000:g}bp')
        books = {k: reference.ledger(issue, k) for k in LABELS}
        # 저장 원장의 identity.lam은 MSE에 직접 더하는 CVaR의 계수다.
        # 정규화 공동 점수의 λ를 복원하고, 기존 결과와 동일한지도 확인한다.
        lam = identity["lam"] * 3.49 / 7.9
        score = rec["metrics"]["mse"]/7.9 + lam*rec["metrics"]["he_cvar99"]/3.49
        if not math.isclose(score, rec["metrics"]["joint"], rel_tol=1.e-12):
            raise ValueError(f"{issue}의 저장 공동 점수와 가중치가 일치하지 않습니다.")
        panels.append((books, name, rec["gamma"], lam, note, issue+"회"))
    return _write(folder, "대표 ELS 8종 · 헤징 성과",
                  "기존 3년물 모의실험의 저장 원장으로 집계했습니다. 새 학습이나 교정 재실행, 실제 시세 백테스트를 수행하지 않았습니다.",
                  panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="저장 원장으로 대표 8개 상품의 성과표를 출력합니다.")
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"reference")
    print(references(parser.parse_args().output))
