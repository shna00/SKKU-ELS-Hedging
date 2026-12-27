"""7179회 말단 재생과 보유량 0 근처의 통제 실험을 CPU로 실행합니다.

1부는 당시 서로 다른 묶음에서 나온 목표 수량을 같은 현금 원장에 재생합니다.
2부는 다른 입력을 고정하고 보유 수량의 부호만 바꾸어 교정을 직접 실행합니다.
아래 실측값은 교육용 시험 사례입니다. 정책 코드와 학습 과정에서는 사용하지 않습니다.
"""
from pathlib import Path
import json
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from els import engine, reference
from els.correction import WeightedPolicy, _CachedWalk
from els.stable48 import Parent

ISSUE = "7179"
START = 768
DAY = 770
M = 8192

# 행 번호는 0부터 시작합니다. 가격은 발행일=100, 수량은 거래 후 총보유량입니다.
# 경로 716은 상태와 말단 목표 수량 두 묶음을, 799는 grouped의 최대 오차 사례를 보존합니다.
# 별도의 연구 서버나 수백만 건의 임시 주문 파일이 필요하지 않습니다.
FIXTURES = {
    716: {
        "spot": [71.78683044897873, 40.14474894834754, 72.41223971979932],
        "holdings": [-0.003327504078250526, 1.0720030070404747, 0.057103142030674986],
        "cash": -4.347612098744311,
        "resume": [
            [-0.04400824886754928, 0.9691927995548938, 0.013318826693380928],
            [2.701956619149959e-05, 1.0248013749022487, 0.04031511425140645],
            [0.0647609592291366, 1.0683008216999619, 0.002788538563795906],
            [0.007792743927989176, 0.9795129536919617, 0.09465327899552899],
            [0.09998146475869603, 1.11609053033428, -0.0021307017158518765],
        ],
        "grouped": [
            [-0.04403098034540376, 0.9691959166998177, 0.01337281106208068],
            [-2.3751009762741637e-05, 1.0247990653980354, 0.040652388681204535],
            [-0.06655938800337588, 1.0759720013950405, 0.01249294793506149],
            [-0.00413715435805017, 0.9760307296447643, 0.09427726714615105],
            [-0.10058418289791152, 1.131494479255661, 0.01861913463168248],
        ],
    },
    799: {
        "spot": [104.80197682762277, 51.72874553501285, 108.03027188131458],
        "holdings": [-0.0031834391190762035, 0.8892783895328459, -0.026484719680490987],
        "cash": 23.263989372348046,
        "grouped": [
            [-0.12215564024704056, 1.1930783314141626, -0.1310419232711787],
            [-0.009919552541219068, 1.0162550710608513, -0.0013550427365262296],
            [-0.3144931814911025, 1.6561709941035265, -0.30989624409586414],
            [-0.028740567019991305, 1.0796453567636606, -0.0076763772530565435],
            [-0.4146957581852954, 1.9130687382200287, -0.4145280317558223],
        ],
    },
}


def replay(m, c, book, z):
    """남은 5회 체결을 재생한다. 여기서 선택한 한 상태만 다음 통제 실험에 전달한다."""
    results = []
    sample = None
    for path, case in FIXTURES.items():
        for mode in ("resume", "grouped"):
            if mode not in case:
                continue
            orders = m.sigma.new_tensor(case[mode])
            history = {}

            class Recorded:
                @staticmethod
                def act(day, spot, hit, elig, h, sleeves=None, *, cash):
                    history[day] = (spot.clone(), hit.clone(), elig.clone(), h.clone(), cash.clone())
                    return orders[day - START:day - START + 1], None

            out = engine.rollout(
                m, c, Recorded(), z[path:path+1], step=START,
                spot=m.sigma.new_tensor([case["spot"]]),
                hit=torch.tensor([True]), elig=torch.zeros((1, c.lz_dim), dtype=torch.bool),
                inventory=m.sigma.new_tensor([case["holdings"]]), cash=m.sigma.new_tensor([case["cash"]]),
            )
            if len(history) != 5 or int(out["redemption_day"][0]) != c.T:
                raise ValueError("말단 재생을 위해 준비한 계약·경로가 달라졌습니다.")
            if path == 716 and mode == "resume":
                sample = history[DAY]
            actual = float(out["discounted_pnl"][0])
            original = float(book["discounted_pnl"][path])
            results.append(dict(path_id=path, mode=mode, discounted_pnl=actual, original=original,
                                abs_error=abs(actual-original), first_asset_orders=orders[:, 0].tolist()))
    return results, sample


def test_sign(policy, state):
    """체결 전 순자산은 고정하고 첫 번째 기초자산의 직전 보유량만 바꾼다."""
    spot, hit, elig, h, cash = state
    lo, hi = policy.parent.bounds(DAY, spot, hit, elig)
    a = policy.bank(DAY, spot.device)
    wealth = cash + (spot*h).sum(1)
    trials, slopes = [], []
    for amount in (-1.e-8, 1.e-8):
        qty = h.clone()
        qty[:, 0] = amount
        # 두 독립적인 초기 포트폴리오를 구성한다. 수량을 바꾸는 추가 체결은 없다.
        balance = cash - (spot * (qty-h)).sum(1)
        torch.testing.assert_close(balance + (spot*qty).sum(1), wealth, rtol=0., atol=1.e-12)
        parent, _ = policy.parent.act(DAY, spot, hit, elig, qty, cash=balance)
        if float(parent[0, 0]) != amount:
            raise ValueError("제1자산의 수량이 부모의 무거래구간에 있어야 합니다.")
        # 첫 미분에서의 경로별 민감도와 탐색 목적의 기울기를 보존한다.
        walk = _CachedWalk(policy, DAY, spot, hit, elig, qty, balance, a)
        slopes.append(walk.tape.samples(parent, True)[3][0])
        _, gradient, fee, metric = walk.differential(parent)
        target, _ = policy.act(DAY, spot, hit, elig, qty, cash=balance)
        diag = policy.last_diagnostic
        trials.append(dict(incoming=amount, cash=float(balance[0]), parent=parent[0].tolist(),
                           gradient=float(gradient[0, 0]), absolute_coefficient=float(fee[0, 0]),
                           metric=float(metric[0, 0]), target=target[0].tolist(),
                           decision=diag["labels"][0], guard=diag["guard"]))

    # 수량 부호가 만기까지 보존되면 최종 청산비용의 미분 차이는 -2 f S_T이다.
    # 현재 상태에서 만기까지 다른 관측일이 없다는 전제에서만 이 검사가 성립한다.
    m = policy.market
    terminal = m.path_segment(spot.expand(len(a), -1), a, DAY)[:, -1, 0]
    delta = slopes[1] - slopes[0]
    changed = delta[:, 0] != 0
    residual = delta[changed, 0] + 2.*m.fee[0]*terminal[changed]
    other_max = float(delta[:, 1:].abs().max())
    if not changed.any() or not torch.isfinite(delta).all():
        raise ArithmeticError("민감도 차이가 발생하는 유한한 경로가 없습니다.")
    residual_max = float(residual.abs().max())
    passed = (residual_max < 1.e-10 and other_max < 1.e-10
              and trials[0]["target"][0] < 0 < trials[1]["target"][0]
              and all(t["decision"] == "proposal" for t in trials))
    return dict(day=DAY, date=m.dates[DAY], spot=spot[0].tolist(), wealth=float(wealth[0]),
                lower=float(lo[0, 0]), upper=float(hi[0, 0]), inner_paths=M, experiments=trials,
                changed_paths=int(changed.sum()), fee_identity_max_error=residual_max,
                other_assets_max_difference=other_max, passed=passed)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, c, net, _, u, gate = reference.load(ISSUE, "cpu")
    if c.T != 773 or any(day >= START for day in c.call_days):
        raise ValueError("7179회에 고정된 예제입니다.")
    book = reference.ledger(ISSUE)
    z = torch.from_numpy(reference.shocks())
    records, state = replay(m, c, book, z)
    policy = WeightedPolicy(m, c, Parent(m, c, net), u=u, gate_u=gate, seed=42,
                            inner_paths=M, query_batch=1, scenario_chunk=M, record_candidates=True)
    result = test_sign(policy, state)
    observed = [r["abs_error"] for r in records]
    torch.testing.assert_close(torch.tensor(observed, dtype=torch.float64),
        torch.tensor([0.31396798700313155, 0., 3.3861268398993616e-5], dtype=torch.float64),
        atol=1.e-10, rtol=0.)
    output = dict(issue=ISSUE, device="cpu", torch=torch.__version__, scope="selected stress example only",
                  recorded_tail_replay=records, controlled_sensitivity=result)
    path = ROOT / "validation" / "zero_crossing.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    if not result["passed"]:
        raise ArithmeticError("기록한 민감도와 이번 환경의 결과가 다릅니다.")


if __name__ == "__main__":
    main()
