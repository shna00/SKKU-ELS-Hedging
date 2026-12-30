"""두 평가 표본의 경로·지급·원장을 검사하고 성과표를 재작성합니다.

python -B -m scripts.rebuild_samples --output runs/samples --export-markets
가중치나 GPU 없이 저장 원장의 수치와 모의 시세를 확인할 수 있습니다.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from els import engine, reference as ref
from els.metrics import read, save_json, seed_for, sha

SAMPLES = ("original", "repeat")
EVENTS = ("path_id", "redemption_day", "event_code", "ki_hit", "redemption_worst", "payout")
KEYS = ("paths", "mean", "std", "mse", "he_cvar95", "he_cvar99", "rho",
        "avg_fees", "turnover", "max_holding", "joint", "objective")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def banks():
    """표본당 서로 독립적으로 생성한 500개 벡터와 각 벡터의 대칭쌍을 대조합니다."""
    z = {}
    seen = set()
    for sample, stream in zip(SAMPLES, ("ens8-final-v1", "ens8-repeat-final-v2")):
        meta = read(ref.sample_root(sample) / "event_review.json")
        seed = seed_for(42, stream)
        require(meta["seed"] == seed and meta["final_stream"] == stream, sample)
        bank = ref.shocks(sample)
        rng = np.random.Generator(np.random.PCG64(seed))
        pos = rng.standard_normal((500, 778, 3))
        require(np.array_equal(bank[::2], pos) and np.array_equal(bank[1::2], -pos),
                f"{sample} 평가 난수 순서가 다릅니다.")
        seen.update(hashlib.sha256(row.tobytes()).digest() for row in bank)
        z[sample] = bank
    require(len(seen) == 2000, "평가 표본에 동일한 외부 충격 경로가 있습니다.")
    return z


def market_path(i, bank):
    """발행일 100 기준 모의 시세. 상환 이후 시장은 남지만 해당 계약은 거래를 종료합니다."""
    m, c = engine.load(i, "cpu")
    spot = torch.full((len(bank), 3), 100., dtype=torch.float64)
    z = torch.from_numpy(bank)
    pieces = [spot[:, None]]
    start = 0
    for end in (*c.call_days, c.T):
        segment = m.path_segment(spot, z[:, start:end], start)
        pieces.append(segment)
        spot, start = segment[:, -1], end
    return m, c, torch.cat(pieces, dim=1)


def check_events(i, sample, bank, books, export):
    base = ref.sample_root(sample)
    event_file = base / f"{i}_events.npz"
    require(sha(event_file) == read(base / "event_review.json")["checks"][i]["event_sha"], i)
    with np.load(event_file, allow_pickle=False) as f:
        events = dict(f)
    np.testing.assert_array_equal(events["path_id"], np.arange(1000))
    for book in books.values():
        for k in EVENTS:
            np.testing.assert_allclose(book[k], events[k], rtol=0, atol=2e-10, equal_nan=False)
    m, c, spot = market_path(i, bank)
    end = events["redemption_day"].astype(np.int64)
    worst = c.ratios(spot[np.arange(1000), end]).amin(-1).numpy()
    np.testing.assert_allclose(worst, events["redemption_worst"], rtol=0, atol=2e-10)
    # 다시 계산한 지급 현가와 무헤지 원장도 대조합니다.
    pv = engine.price_samples(m, c, torch.from_numpy(bank))["whole"].numpy()
    premium = read(ref.REF / "prices.json")[i]["premium"]
    np.testing.assert_allclose(premium - pv, books["none"]["discounted_pnl"], rtol=0, atol=2e-10)
    arrays = dict(spot=spot.numpy(), dates=np.array(m.dates[:c.T+1]),
                  hedge_days=np.asarray(c.hedge_days),
                  asset_order=np.asarray(read(ref.REF / "issuance.json")["markets"][i]["assets"]),
                  **events)
    if sample == "repeat":
        # 전달한 일별 가격 파일은 입력으로 쓰지 않고 독립적으로 재생성한 뒤 대조합니다.
        with np.load(base / "markets" / f"{i}_repeat.npz", allow_pickle=False) as stored:
            for key, value in arrays.items():
                if key == "spot":
                    np.testing.assert_allclose(stored[key], value, rtol=1e-12, atol=1e-10)
                else:
                    np.testing.assert_array_equal(stored[key], value)
    if export is not None:
        np.savez_compressed(export / f"{i}_{sample}.npz", **arrays)
    return float(np.max(np.abs(worst - events["redemption_worst"])))


def build(folder, export_markets=False):
    """2,000경로 지표는 원장을 이어 붙인 뒤 새로 계산합니다."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    export = folder / "markets" if export_markets else None
    if export is not None:
        export.mkdir(exist_ok=True)
    z = banks()
    audit = {"unique_shocks": 2000, "contracts": {}, "sample_hashes": {
        s: sha(ref.sample_root(s) / "final.npy") for s in SAMPLES}}
    with (folder/"paths.csv").open("w", encoding="utf-8-sig", newline="") as f, \
         (folder/"strategies.csv").open("w", encoding="utf-8-sig", newline="") as g:
        paths, scores = csv.writer(f), csv.writer(g)
        paths.writerow(("issue", "sample", "combined_id", "pair_in_sample", *EVENTS, *ref.ARMS))
        scores.writerow(("issue", "sample", "strategy", *KEYS))
        for i in ref.ISSUES:
            items = audit["contracts"][i] = {}
            gamma = read(ref.REF / "ledger" / f"{i}_weighted_final.json")["gamma"]
            for sample in (*SAMPLES, "combined"):
                books = {a: ref.ledger(i, a, sample) for a in ref.ARMS}
                for arm, book in books.items():
                    metrics = ref.summary(book, gamma)
                    if sample != "combined":
                        row = read(ref.sample_root(sample) / "ledger" / f"{i}_{arm}_final.json")
                        require(row["gamma"] == gamma, "경로별 위험회피계수 불일치")
                        for k in KEYS:
                            if k in row["metrics"]:
                                np.testing.assert_allclose(metrics[k], row["metrics"][k], rtol=1e-11, atol=1e-11)
                    scores.writerow((i, sample, arm, *(metrics[k] for k in KEYS)))
                if sample == "combined":
                    continue
                items[sample] = {"max_abs_worst_error": check_events(i, sample, z[sample], books, export)}
                for j in range(1000):
                    paths.writerow((i, sample, 1000*SAMPLES.index(sample)+j, j//2,
                                    *(books["none"][k][j] for k in EVENTS),
                                    *(books[a]["discounted_pnl"][j] for a in ref.ARMS)))
            print(i, "OK", flush=True)
    save_json(folder/"audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/samples"))
    parser.add_argument("--export-markets", action="store_true", help="16개 상품·표본별 일별 시세 NPZ 저장")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest == ref.ROOT or any(dest.is_relative_to(ref.ROOT/k) for k in ("checkpoints", "reference", "results", "validation")):
        parser.error("배포 파일을 보존하려면 runs/ 아래 또는 별도 경로를 지정하세요.")
    torch.set_num_threads(2)
    build(dest, args.export_markets)
