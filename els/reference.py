"""대표 8개 계약의 검증용 입력과 모델을 읽습니다. 별도 연구 폴더가 필요 없습니다."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from . import engine, models
from .metrics import read, sha, metrics

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
ISSUES = ("11690", "26900", "7589", "27232", "2599", "22879", "7179", "27969")
ARMS = ("none", "a48", "r42", "r43", "r44", "r45", "r46", "ens", "weighted")


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(issue, device="cpu", arm="ens"):
    """같은 계약의 앵커와 잔차망만 연결합니다. 금액은 발행 액면 100 단위입니다.

    반환 순서: 시장, 계약, 부모망, 독립 MC 발행가, 탐색용 u, 검사용 gate_u.
    단일 시드 평가(arm='r42' 등)는 허용하되 교정 임계값은 앙상블에만 제공합니다.
    """
    i = str(issue)
    _check(i in ISSUES and arm in ARMS[:-1], "상품 또는 부모 전략을 확인하세요.")
    m, c = engine.load(i, device)
    path = ROOT / "checkpoints" / i
    cfg = read(path / "thresholds.json")
    premium = read(REF / "prices.json")[i]["premium"]
    ident = cfg["identity"]
    _check(ident["issue"] == i and ident["premium"] == premium and
           ident["cap"] == 48 and ident["fee"] == .0003 and ident["clock"] == "same-close",
           "계약과 모델의 학습 조건이 다릅니다.")
    model_id = hashlib.sha256(json.dumps(
        {"architecture": "mean clipped endpoints", "weights": cfg["members"]},
        sort_keys=True).encode()).hexdigest()
    _check(model_id == cfg["parent_sha"], "앙상블 구성 불일치")

    def state(key):
        pt = path / (key + ".pt")
        meta = read(path / (key + ".json"))
        _check(sha(pt) == meta["parent_sha"] == cfg["members"][i+"_"+key], "가중치 파일 오류")
        item = torch.load(pt, map_location="cpu", weights_only=True)
        _check(item["identity"] == meta["identity"] and item["best_step"] == meta["best_step"]
               and item["identity"]["issue"] == i, "최적 모델 검증 실패")
        return item["model"]

    if arm == "none":
        return m, c, None, premium, None, None
    anchor = models.Policy("anchor", None)
    anchor.load_state_dict(state("anchor"))
    anchor.eval().requires_grad_(False)

    def member(key):
        net = models.Policy("res", 48., anchor, seed=int(key[1:]))
        weights = state(key)
        _check(all(torch.equal(t, weights["anchor."+k]) for k, t in anchor.state_dict().items()),
               "시드 사이의 앵커가 다릅니다.")
        net.load_state_dict(weights)
        return net

    u = gate_u = None
    if arm == "ens":
        net = models.Ensemble(anchor, [member("r"+str(j)).net for j in range(42, 47)], 48.)
        for k in ("u", "gate_u"):
            src = path / (k+".npy")
            _check(sha(src) == cfg[k+"_sha"], "검증 표본 지문 불일치")
            sample = np.load(src, allow_pickle=False)
            _check(len(sample) == 65536 and np.quantile(-sample, .99, method="inverted_cdf") == cfg[k],
                   "고정 임계값 불일치")
        u, gate_u = cfg["u"], cfg["gate_u"]
    elif arm == "a48":
        net = models.Policy("clipped", 48., anchor)
    else:
        net = member(arm)
    return m, c, net.to(device).eval().requires_grad_(False), premium, u, gate_u


def sample_root(sample="original"):
    """개별 평가 표본의 경로. 누적은 두 파일을 읽고 계산합니다."""
    _check(sample in ("original", "repeat"), "표본은 original 또는 repeat입니다.")
    return REF if sample == "original" else REF / "repeat"


def shocks(sample="original"):
    """표본당 외부 500쌍, combined는 기존과 추가 순서로 연결한 1,000쌍. 학습·폭 선택·독립 검사에서 사용하지 않습니다."""
    if sample == "combined":
        return np.concatenate((shocks(), shocks("repeat")))
    base = sample_root(sample)
    path = base / "final.npy"
    _check(sha(path) == read(base / "event_review.json")["final_sha"], "외부 난수 오류")
    bank = np.load(path, allow_pickle=False)
    _check(bank.shape == (1000, 778, 3) and bank.dtype == np.float64, "외부 난수 규격 오류")
    return bank


def ledger(issue, arm="weighted", sample="original"):
    """원본 계산의 경로별 결과를 읽습니다. 새로운 계산 결과와 분리합니다."""
    _check(str(issue) in ISSUES and arm in ARMS, "알 수 없는 상품 또는 전략")
    if sample == "combined":
        a, b = (ledger(issue, arm, key) for key in ("original", "repeat"))
        _check(a.keys() == b.keys(), "표본 간 원장 항목 불일치")
        combined = {k: np.concatenate((a[k], b[k])) for k in a}
        combined["path_id"] = np.arange(2000, dtype=a["path_id"].dtype)
        return combined
    stem = sample_root(sample) / "ledger" / f"{issue}_{arm}_final"
    info = read(stem.with_suffix(".json"))
    path = stem.with_suffix(".npz")
    _check(sha(path) == info["ledger_sha"], "저장 원장 지문 불일치")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def summary(book, gamma, lam=1.15):
    """음수 PnL이 손실입니다. 공동점수 이외의 두 지표를 따로 보존합니다."""
    vals = metrics(book, gamma)
    vals["joint"] = vals["mse"]/7.9 + lam*vals["he_cvar99"]/3.49
    vals["objective"] = vals["joint"]*7.9
    return vals
