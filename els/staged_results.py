"""저장한 경로 묶음 → 단일 원장·성과표 → 그림. 학습망·교정기를 호출하지 않는다."""
from pathlib import Path

import numpy as np

from . import experiment, reference, report
from .metrics import atomic, read, save_json, sha

PARENTS = ("none", "ens")
CORRECTED = ("weighted",)


def _blocks(folder, identity):
    """파일 개수만 믿지 않고 기대하는 경로 번호와 각 묶음의 지문을 확인한다."""
    n, width = identity["paths"], identity["outer_batch"]
    manifest_hash = sha(folder/"simulation.json") if "bank_sha256" in identity else None
    books = {}
    for arm in identity["strategies"]:
        parts = []
        for start in range(0, n, width):
            path = folder/"blocks"/f"{arm}_{start:07d}.npz"
            parts.append(experiment.load_block(path, start, min(n-start, width),
                                               manifest_hash=manifest_hash))
        books[arm] = {k: np.concatenate([b[k] for b in parts]) for k in parts[0]}
    return books


def collect(root, record, *, parents_only=False):
    """Stage 1과 2의 모델·경로·임계값·상환 사건이 다르면 보고서 생성을 거부한다."""
    expected = record["simulation"]
    books = {}
    if record.get("workflow") == "split-v1":
        sources = [("stage1", PARENTS)]
        if not parents_only:
            sources.append(("stage2", CORRECTED))
    else:
        # 구버전 scripts.new_product에서 이미 평가를 끝낸 고객도 원장을 다시 쓸 수 있다.
        sources = [("evaluation", PARENTS + CORRECTED)]
    for name, arms in sources:
        folder = root/name
        identity = read(folder/"simulation.json")
        if identity != dict(expected, strategies=list(arms)):
            raise ValueError(f"{name}의 계약·모델·난수·교정 조건이 다릅니다.")
        books.update(_blocks(folder, identity))
    report._align(books)
    return books


def aggregate(root, record):
    """전체 표본을 연결한 뒤 위험도를 계산한다. 부분 묶음별 CVaR를 평균하지 않는다."""
    books = collect(root, record)
    folder = root/"report"
    opts = record["render"]
    rows = report._summary(books, **opts)[1]
    atomic(folder/"summary.csv", lambda f: f.write(report._table_bytes(rows)))
    save_json(folder/"metrics.json", {k: reference.summary(v, opts["gamma"], opts["lam"])
                                      for k, v in books.items()})
    # 한 행이 하나의 시장 경로다. 세 손익은 동일한 경로와 상환 사건을 가리킨다.
    base = books["none"]
    table = [{**{k: base[k][j] for k in report.REQUIRED[:6]},
              **{arm: b["discounted_pnl"][j] for arm, b in books.items()}}
             for j in range(len(base["path_id"]))]
    atomic(folder/"paths.csv", lambda f: f.write(report._table_bytes(table)))
    ledger = folder/"ledger.npz"
    flat = {arm+"_"+k: v for arm, book in books.items() for k, v in book.items()}
    atomic(ledger, lambda f: np.savez_compressed(f, **flat))
    save_json(folder/"aggregate.json", dict(sha256=sha(ledger), render=opts,
              simulation=record["simulation"], arms=list(books)))
    return folder/"summary.csv"


def plot(root, record):
    """원장만 읽어 HTML과 개별 SVG를 다시 만든다. 새 경로나 가중치는 필요 없다."""
    folder = Path(root)/"report"
    meta = read(folder/"aggregate.json")
    ledger = folder/"ledger.npz"
    if (meta["sha256"] != sha(ledger) or meta["render"] != record["render"]
            or meta["simulation"] != record["simulation"]
            or meta["arms"] != list(PARENTS + CORRECTED)):
        raise ValueError("집계 원장이 달라졌습니다. 원본을 확인하고 aggregate를 다시 실행하세요.")
    with np.load(ledger, allow_pickle=False) as f:
        books = {a: {k[len(a)+1:]: f[k] for k in f.files if k.startswith(a+"_")}
                 for a in meta["arms"]}
    return report.make(books, folder, **meta["render"], figures=folder/"figures",
                       write_csv=False)
