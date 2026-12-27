"""공통 미래 시나리오를 사용하여 빠른 계산식과 느린 현금 원장을 직접 대조한다.

CPU에서도 실행할 수 있도록 이 파일의 경로 수는 검증용으로만 작게 설정했다.
대표상품과 기존 연구 코드의 주문 대조는 scripts/check_actions.py에서 확인한다.
"""
from pathlib import Path
import unittest

import torch
import yaml

from els import config, engine, models
from els.correction import WeightedPolicy
from els.dual_policy import _guard, _screen
from els.joint_stage2 import joint_score
from els.mse_stage2 import signed_proposal
from els.newbank import Tape
from els.stable48 import Parent
from els.stage2 import ConditionalOracle


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def build(m, c, **kwargs):
    dims = dict(dim=m.dim, lz_dim=c.lz_dim)
    anchor = models.Policy("anchor", None, **dims)
    # 임의 초기화에 의존하지 않도록, 작은 보유량을 갖는 연습용 앵커를 쓴다.
    with torch.no_grad():
        anchor.net[-1].bias.copy_(torch.linspace(-0.02, 0.04, m.dim))
    residual = models.Policy("res", m.cap, anchor, **dims)
    net = models.Ensemble(anchor, [residual.net], m.cap)
    parent = Parent(m, c, net)
    settings = dict(u=0.3, gate_u=0.4, query_batch=3, scenario_chunk=5,
                    inner_paths=16, record_candidates=True)
    settings.update(kwargs)
    return WeightedPolicy(m, c, parent, **settings)


def state(m, c):
    spot = m.sigma.new_full((3, m.dim), 100.)
    spot[1] = 95.
    spot[2] = 103.
    ki = torch.zeros(3, dtype=torch.bool)
    elig = c.initial_eligibility(3).clone()
    inventory = torch.full_like(spot, 0.1)
    cash = 100. - (spot * inventory).sum(1)
    return spot, ki, elig, inventory, cash


class TestCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def assert_oracles_equal(self, m, c, day):
        policy = build(m, c)
        x = state(m, c)
        bank = policy.bank(day, m.device)
        torch.testing.assert_close(bank[::2], -bank[1::2], atol=0., rtol=0.)
        self.assertFalse(torch.equal(bank, policy.guard_bank(day, m.device)))
        candidate = policy.parent.act(day, *x[:4], cash=x[4])[0]
        tape = Tape(policy, day, *x, bank)
        oracle = ConditionalOracle(policy, day, *x, bank)
        # 기초자산별 반대 매매가 실제 발생하도록 기존 보유량과 다른 후보도 검사한다.
        for q in (candidate, x[3], -x[3]):
            wanted = oracle.samples(q, True)
            found = tape.samples(q, True)
            for a, b in zip(wanted, found):
                torch.testing.assert_close(a, b, atol=1.e-8, rtol=1.e-8)
            rows = torch.tensor([0, 2])
            torch.testing.assert_close(tape.samples(q[rows], False, rows=rows), wanted[0][rows],
                                       atol=1.e-8, rtol=1.e-8)
        # 액면 100 기준 손익의 도함수. 오늘 거래비용의 미분은 별도 합산한다.
        q = -x[3]
        _, dx, _, funded = tape.samples(q, True)
        d = torch.full_like(q, 1.e-5)
        slope = (oracle.samples(q+d, False) - oracle.samples(q-d, False)) / (2.e-5)
        fee_slope = (m.fee * x[0] * (q-x[3]).sign()).sum(1, keepdim=True)
        torch.testing.assert_close(slope, funded.sum(2) - dx*fee_slope, atol=1.e-7, rtol=1.e-7)
        fast = policy.act(day, *x[:4], cash=x[4])[0]
        labels = policy.last_diagnostic["labels"]
        policy.accelerated = False
        direct = policy.act(day, *x[:4], cash=x[4])[0]
        self.assertEqual(labels, policy.last_diagnostic["labels"])
        torch.testing.assert_close(fast, direct, atol=1.e-8, rtol=1.e-8)

    def test_1_2_4_assets(self):
        for name in ("one_star", "two_star", "four_star"):
            with self.subTest(name=name):
                m, c = config.load(EXAMPLES / f"{name}.yaml")
                self.assert_oracles_equal(m, c, 0)

    def test_variable_lizard_and_non_trading_days(self):
        # 자산 한 개에 리자드 네 번을 두어 상태 슬롯 수가 자산 수와 다른 계약을 확인한다.
        raw = yaml.safe_load((EXAMPLES / "one_star.yaml").read_text(encoding="utf-8-sig"))
        maturity = raw["product"]["schedule"][-1]
        rows = [dict(date=f"2026-01-{d:02d}", barrier=1., amount=100.1,
                     lizard_barrier=0.985, lizard_amount=100.05) for d in (7, 9, 13, 15)]
        raw["product"]["schedule"] = rows + [maturity]
        raw["product"]["ki_barrier"] = 0.94
        raw["trading"]["position_limit"] = 0.12
        raw["training"]["lambda"] = 0.7
        raw["calendar"] = dict(hedge_days=[True, False]*4 + [True, True])
        m, c = config.load(raw)
        self.assertEqual(c.lz_dim, 4)
        self.assertEqual(build(m, c).lamb, 0.7)
        self.assert_oracles_equal(m, c, 0)

    def test_observation_date_and_forecast(self):
        m, c = config.load(EXAMPLES / "two_star.yaml")
        day = 1
        m, c = config.refresh(m, c, day, dict(as_of=m.dates[day], sigma=[.25, .29],
                                  q=[.012, .014], corr=[[1., .20], [.20, 1.]],
                                  zero_curve=dict(tenors=[.25, 1], rates=[.025, .027])))
        self.assert_oracles_equal(m, c, day)
        policy = build(m, c)
        x = state(m, c)
        # 이미 갱신된 정보를 이전 거래일에 소급 적용하면 안 된다.
        with self.assertRaises(ValueError):
            policy.act(0, *x[:4], cash=x[4])
        # 100 이상이면 첫 회차에서 상환되므로 새 주문을 내지 않는다.
        with self.assertRaises(ValueError):
            policy.act(c.call_days[0], *x[:4], cash=x[4])

    def test_independent_check(self):
        # 순서대로 개선·악화·동점. 가중합의 평균과 단측 상한을 모두 검사한다.
        x = torch.ones((3, 8), dtype=torch.float64)
        y = x.clone()
        y[0] *= .25
        y[1] *= 2.
        trace = {}
        accept, counts = _guard(x, y, 0.5, "weighted", 1.15, 1.e-9, trace)
        self.assertEqual(accept.tolist(), [True, False, False])
        self.assertTrue(all(int(v) == 1 for v in counts.values()))
        torch.testing.assert_close(x.new_tensor(trace["mean"]),
                    joint_score(-y, 1.15, 0.5)-joint_score(-x, 1.15, 0.5))
        # 후보 중복은 제거한다. 동점은 부모로 남아 B 표본 검사도 생략한다.
        a = x[:, :2]
        b = a * .5
        trials = [(a, x[:, 0], x[:, 0]), (b, y[:, 0], y[:, 0]), (b, y[:, 0], y[:, 0])]
        target, index, counts = _screen(trials, "weighted", 1.15, 1.e-9)
        self.assertEqual(int(counts["screen_candidates"]), 3)
        self.assertEqual(index.tolist(), [1, 0, 0])
        torch.testing.assert_close(target, torch.vstack([b[0], a[1:]]))

    def test_position_limits_and_invalid_settings(self):
        m, c = config.load(EXAMPLES / "four_star.yaml")
        x = state(m, c)
        grad = x[0].new_tensor([1.e6, -1.e6, 1.e6, -1.e6])
        order = signed_proposal(x[0]*0., grad, m.fee, 1., x[0], x[3], m.cap)
        torch.testing.assert_close(x[3] + order/x[0], (-grad.sign()*m.cap).expand_as(order))
        for invalid in (2, 3, 5, 4.5):
            with self.assertRaises(ValueError):
                build(m, c, inner_paths=invalid)

    def test_closeout_and_chunk_sizes(self):
        m, c = config.load(EXAMPLES / "two_star.yaml")
        # 거래 가능일마다 시장 상태를 읽고, 조기상환이 결정된 뒤에는 거래하지 않는다.
        z = m.sigma.new_zeros((3, c.T, m.dim))
        z[0] = 1.
        z[1] = -1.
        policies = [build(m, c), build(m, c, scenario_chunk=16, query_batch=1)]
        a, b = [engine.rollout(m, c, p, z, premium=100.) for p in policies]
        self.assertEqual(int(a["redemption_day"][0]), c.call_days[0])
        self.assertEqual(int(a["redemption_day"][1]), c.T)
        count = sum(sum(c.hedge_days[:int(d)]) for d in a["redemption_day"])
        for p in policies:
            self.assertEqual(p.gate_counts["decisions"], count)
            self.assertEqual(sum(p.decision_counts.values()), count)
        for field in a:
            torch.testing.assert_close(a[field], b[field], atol=1.e-8, rtol=1.e-8)


if __name__ == "__main__":
    unittest.main()
