"""원본 8개 상품의 주문·미분·독립 검사와 기술이전 모듈을 직접 대조합니다.

배포본에 포함된 비교 기준 파일로 CPU에서 다시 검증할 수 있습니다. 처음 기준 파일을
만드는 연구실에서는 --make-reference에 신뢰하는 원본 코드 루트를 명시합니다.
이 검사는 시점별 비교이며, 전체 1,000경로를 처음부터 교정한 결과와 구분합니다.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "validation"
ISSUES = ("11690", "26900", "7589", "27232", "2599", "22879", "7179", "27969")


def snapshot(issue, legacy, early_n):
    if legacy:
        from stageworker import _source
        from correction import WeightedPolicy
        from newbank import Tape
        market, c, parent, row = _source(issue, "cpu")
        premium, u, gate_u = row["identity"]["premium"], row["u"], row["gate_u"]
    else:
        from els.reference import load
        from els.stable48 import Parent
        from els.correction import WeightedPolicy
        from els.newbank import Tape
        market, c, net, premium, u, gate_u = load(issue, "cpu")
        parent = Parent(market, c, net)

    rows = []
    # 발행일은 모든 관측 회차를 통과할 수 있는 짧은 표본, 만기 직전은 표준 예산을 씁니다.
    days = [k for k in range(c.T) if c.hedge_days[k] and k not in c.call_days]
    for day, inner in [(0, early_n), (days[-3], 8192)]:
        policy = WeightedPolicy(market, c, parent, u=u, gate_u=gate_u, seed=42, phase="simulation",
                                query_batch=3, scenario_chunk=min(inner, 4096),
                                inner_paths=inner, record_candidates=True)
        if day == 0:
            s = torch.full((1, 3), 100., dtype=torch.float64)
            ki = torch.tensor([c.initial_hit])
            elig = c.initial_eligibility(1)
            h = torch.zeros_like(s)
            cash = s.new_tensor([premium])
        else:
            # 독립적인 시험 상태입니다. 실제 확정 시장 경로의 성과를 나타내지 않습니다.
            s = torch.tensor([[91., 91.5, 92.], [68.3, 79., 105.], [101., 104., 98.]],
                             dtype=torch.float64)
            ki = torch.tensor([False, c.ki, False])
            elig = torch.zeros((3, 3), dtype=torch.bool)
            h = s.new_tensor([[0., 0., 0.], [2.83, -3.37, .13], [.2, 0., .5]])
            cash = s.new_tensor([premium, 92., 102.]) - (s*h).sum(1)

        target, _ = policy.act(day, s, ki, elig, h, cash=cash)
        diag = policy.last_diagnostic
        a, b = policy.bank(day, s.device), policy.guard_bank(day, s.device)
        if torch.equal(a, b) or any(not torch.equal(x[::2], -x[1::2]) for x in (a, b)):
            raise ValueError("A·B 난수 분리 또는 대칭 경로 짝을 확인하세요.")
        # 두 난수와 동일한 정책을 사용했는지 지문을 남기고 표본 손익·민감도도 대조합니다.
        digest = hashlib.sha256(a.numpy().tobytes() + b.numpy().tobytes()).hexdigest()
        probes = Tape(policy, day, s, ki, elig, h, cash, a[:16]).samples(target, True)
        rows.append(dict(day=day, inner=inner, count=len(s), shocks=digest,
                         selected=target.tolist(), parent=diag["parent_target"],
                         finalist=diag["screen_target"], labels=diag["labels"],
                         counts=diag["gate_counts"], checked=diag["checked_rows"],
                         candidates=diag["visited_targets"], guard=diag["guard"],
                         samples=[p.tolist() for p in probes]))
    return rows


def compare(left, right):
    import numpy as np
    rows = []
    for x, y in zip(left, right, strict=True):
        for name in ("day", "inner", "count", "shocks", "labels", "counts", "checked"):
            if x[name] != y[name]:
                raise ValueError(f"{name} mismatch")
        diffs = {}
        def check(key, a, b):
            np.testing.assert_allclose(a, b, atol=1.e-8, rtol=1.e-8, equal_nan=False)
            diffs[key] = float(np.max(np.abs(np.asarray(a, float)-np.asarray(b, float))))
        for k in ("selected", "parent", "finalist", "candidates"):
            check(k, x[k], y[k])
        if x["guard"].keys() != y["guard"].keys():
            raise ValueError("독립 검사 기록 항목이 다릅니다.")
        for k in x["guard"]:
            check("guard_"+k, x["guard"][k], y["guard"][k])
        for k, a, b in zip(("terminal_pnl", "cash_derivative", "asset_derivative", "funded_derivative"),
                          x["samples"], y["samples"], strict=True):
            check(k, a, b)
        rows.append(dict(day=x["day"], inner=x["inner"], outer=x["count"],
                         labels=x["labels"], checked=x["checked"], max_abs_diff=diffs))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-reference", type=Path,
                        help="원본 연구 프로젝트를 직접 읽어서 재현 기준을 만드는 경우만 지정")
    parser.add_argument("--early-paths", type=int, default=64)
    args = parser.parse_args()
    if args.make_reference and (args.early_paths < 16 or args.early_paths % 2):
        parser.error("--early-paths는 16 이상의 짝수여야 합니다.")
    torch.set_num_threads(2)
    source = args.make_reference
    sys.path.insert(0, str(source.resolve() if source else ROOT))
    filepath = REPORT / "action_reference.json"
    system = {"python": sys.version.split()[0], "torch": torch.__version__, "device": "cpu"}
    result = dict(environment=system, scope="conditional decisions and first 16 conditional samples",
                  atol=1.e-8, rtol=1.e-8, issues={})
    if not source:
        ref = json.loads(filepath.read_text(encoding="utf-8"))
        result["reference_environment"] = ref["environment"]
        result["reference_sha256"] = hashlib.sha256(filepath.read_bytes()).hexdigest()
    for issue in ISSUES:
        t = time.perf_counter()
        if source:
            result["issues"][issue] = snapshot(issue, True, args.early_paths)
        else:
            expected = ref["issues"][issue]
            got = snapshot(issue, False, expected[0]["inner"])
            result["issues"][issue] = compare(expected, got)
        print(issue, "ok", round(time.perf_counter()-t, 1), "sec", flush=True)
    if not source:
        filepath = REPORT / "action_parity.json"
        result["passed"] = True
    filepath.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

