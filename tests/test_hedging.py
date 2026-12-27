"""일별 주문·체결과 일괄 모의평가의 회계 일치 여부를 검증한다.

작은 내부 표본과 예제용 가중치는 구현을 검증하는 데만 사용한다. 실험 성과를
보고할 때는 해당 상품에 학습된 가중치와 정식 경로 수를 사용한다.
"""
import json
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from els import config, engine, models, training
from els.hedging import Hedger, EVENTS


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def spec(name):
    return yaml.safe_load((EXAMPLES / (name + "_star.yaml")).read_text(encoding="utf-8-sig"))


def account(name="two", **overrides):
    """롱과 숏이 함께 발생하는 결정적 연습용 앵커를 만든다."""
    m, c = config.load(spec(name) if isinstance(name, str) else name)
    args = dict(dim=m.dim, lz_dim=c.lz_dim)
    anchor = models.Policy("anchor", None, **args)
    with torch.no_grad():
        anchor.net[-1].weight.zero_()
        anchor.net[-1].bias.copy_(torch.linspace(.15, -.08, m.dim))
    residual = models.Policy("res", m.cap, anchor, **args)
    model = models.Ensemble(anchor, [residual.net], m.cap)
    args = dict(strategy="ens", inner_paths=16, scenario_chunk=7, query_batch=1)
    args.update(overrides)
    return Hedger(m, c, model, 99.8, 1.2, 1.4, **args)


def advance(acct, prices, **options):
    acct.recommend(acct.next_date, prices, **options)
    return acct.accept_simulated()


class DailyHedging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls._threads)

    def test_online_ledger_matches_rollout(self):
        # 일괄 원장은 정규화 시세를, 일별 운용은 원시 지수를 입력받는다.
        for name, strategy, sign in (("one", "none", 1), ("two", "ens", -1),
                                     ("four", "ens", 1), ("two", "weighted", -1)):
            with self.subTest(product=name, strategy=strategy):
                acc = account(name, strategy=strategy)
                m, c = acc.m, acc.c
                z = torch.full((1, m.steps, m.dim), sign * 1.25, dtype=torch.float64)
                actions = {}
                def observe(day, ids, spot, ki, elig, before, after):
                    actions[day] = after.clone()
                batch = engine.rollout(m, c, None if strategy == "none" else acc.policy,
                                       z, premium=99.8, on_trade=observe)
                path = m.path_segment(m.q.new_full((1, m.dim), 100.), z, 0)[0]
                prices = [list(m.issue_closes)] + (path * m.q.new_tensor(m.issue_closes) / 100.).tolist()
                daily = account(name, strategy=strategy)
                while daily.next_date:
                    t = daily.day+1
                    day = advance(daily, prices[t])
                    if t in actions:
                        torch.testing.assert_close(daily.h, actions[t], atol=1e-9, rtol=1e-9)
                self.assertEqual(daily.day, batch["redemption_day"].item())
                self.assertEqual(day["event"], EVENTS[int(batch["event_code"][0])])
                self.assertEqual(day["ki"], bool(batch["ki_hit"][0]))
                self.assertAlmostEqual(day["payout"], batch["payout"].item(), 10)
                self.assertAlmostEqual(day["discounted_pnl"], batch["discounted_pnl"].item(), 8)
                fees = sum(row["fee"]*m.discount[t].item() for t, row in enumerate(daily.history))
                self.assertAlmostEqual(fees, batch["discounted_fees"].item(), 10)
                self.assertEqual(daily.h.abs().sum(), 0.)
                self.assertAlmostEqual(daily.settle(day["payment_date"]),
                                       day["discounted_pnl"]/c.pay_df[daily.day], 12)

    def test_live_quantities_partial_fill_and_cash(self):
        params = spec("two")
        params["trading"]["proportional_cost_bps"] = [3., 8.]
        a = account(params)
        initial = a.recommend(a.next_date, [200., 250.])
        # 원금 10,000과 원시 종가 200·250으로 주문 단위를 바꾼다.
        self.assertGreater(initial["order"][0], 0.)
        self.assertLess(initial["order"][1], 0.)
        for q, raw, close in zip(initial["order"], initial["raw_units"], (200., 250.)):
            self.assertAlmostEqual(q*10000, raw*close, 11)
        self.assertEqual(a.day, -1)
        self.assertEqual(a.h.abs().sum().item(), 0.)
        self.assertEqual(a.cash.item(), 99.8)
        with self.assertRaises(ValueError):
            a.record_execution(initial["raw_units"])
        with self.assertRaises(ValueError):
            a.record_execution([-n for n in initial["order"]])
        q0, q1 = [q/2 for q in initial["order"]]
        initial["order"][0] = 10.  # 외부에 반환한 사본의 변경은 내부 장부에 영향을 주지 않는다.
        row = a.record_execution([q0, q1], fill_prices=[198., 245.])
        fee = abs(q0)*99*.0003 + abs(q1)*98*.0008
        self.assertAlmostEqual(row["fee"], fee, 12)
        self.assertAlmostEqual(row["cash_after"], 99.8 - q0*99 - q1*98 - fee, 12)
        self.assertEqual(row["holdings"], [q0, q1])
        self.assertEqual(row["order"][0], q0*2)
        following = a.recommend(a.next_date, [195., 249.])
        self.assertEqual(following["inventory"], [q0, q1])
        self.assertAlmostEqual(following["order"][0], q0, 12)
        self.assertAlmostEqual(following["order"][1], q1, 12)
        skipped = a.record_execution([0, 0])
        self.assertEqual(skipped["holdings"], [q0, q1])
        self.assertEqual(skipped["fee"], 0.)
        self.assertEqual(skipped["cash_after"], following["cash_before"])

    def test_holiday_and_knock_in(self):
        p = spec("two")
        m, _ = config.load(p)
        masks = [[True, True] for _ in m.dates]
        masks[1][1] = False
        p["calendar"] = {"dates": list(m.dates), "open_masks": masks}
        a = account(p)
        advance(a, [200., 250.])
        closed = advance(a, [192., 199.])
        self.assertEqual(closed["action"], "no_trade_day")
        self.assertEqual(closed["order"], [0., 0.])
        self.assertFalse(closed["ki"])
        self.assertTrue(advance(a, [192., 199.])["ki"])
        while a.next_date:
            record = advance(a, [192., 249.])
        self.assertTrue(record["ki"])
        self.assertEqual(record["event"], "maturity_loss")
        self.assertAlmostEqual(record["payout"], 96., 12)

    def test_redemption_closes_inventory_and_pays_once(self):
        a = account("four")
        for t in range(4):
            advance(a, [100., 130., 95., 160.])
        fix = a.recommend(a.next_date, [98., 130., 95., 160.])
        self.assertEqual(fix["event"], "lizard")
        self.assertEqual(fix["action"], "liquidate")
        self.assertEqual(fix["payout"], 100.05)
        self.assertEqual(fix["payment_date"], "2026-01-13")
        with self.assertRaises(ValueError):
            a.record_execution([x/2 for x in fix["order"]])
        closed = a.accept_simulated()
        self.assertEqual(closed["holdings"], [0.]*4)
        self.assertGreater(closed["fee"], 0.)
        self.assertIsNone(a.next_date)
        self.assertFalse(a.settled)
        with self.assertRaises(ValueError):
            a.recommend("2026-01-12", [100., 130., 95., 160.])
        with self.assertRaises(ValueError):
            a.settle("2026-01-12")
        balance = a.settle("2026-01-13")
        self.assertAlmostEqual(balance, closed["cash_after"] * a.m.discount[a.day].item()
                               / a.c.pay_df[a.day] - 100.05, 11)
        with self.assertRaises(ValueError):
            a.settle("2026-01-13")

    def test_resume_and_market_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.json"
            a = account()
            advance(a, [200., 250.])
            advance(a, [180., 250.])
            past_market = a.m
            prior_h, prior_cash = a.h.clone(), a.cash.clone()
            update = dict(as_of=a.next_date, q=[.07, .06], sigma=[.35, .27],
                          zero_curve={"tenors": [1.], "rates": [.12]})
            decision = a.recommend(a.next_date, [190., 250.], update=update)
            expected = prior_cash * past_market._growth[1] + (
                prior_h * past_market.dividend(prior_h.new_tensor([95., 100.]), 1)).sum()
            self.assertAlmostEqual(expected.item(), decision["cash_before"], 12)
            with self.assertRaises(ValueError):
                a.save(path)
            a.accept_simulated()
            a.save(path)
            b = account().restore(path)
            self.assertTrue(bool(b.hit.item()))
            self.assertEqual(a.history, b.history)
            self.assertEqual(b.m.sigma.tolist(), [.35, .27])
            torch.testing.assert_close(a.m.discount, b.m.discount)
            self.assertEqual(a.day, b.day)
            self.assertEqual(b.next_date, "2026-01-08")
            while a.next_date:
                self.assertEqual(advance(a, [192., 250.]), advance(b, [192., 250.]))
            a.save(path)
            c = account().restore(path)
            self.assertEqual(c.redemption, a.redemption)
            self.assertFalse(c.settled)
            balance = c.settle(c.redemption["payment_date"])
            c.save(path)
            paid = account().restore(path)
            self.assertEqual(paid.cash.item(), balance)
            self.assertTrue(paid.settled)
            self.assertIsNone(paid.next_date)
            with self.assertRaises(ValueError):
                account(strategy="none").restore(path)
            snap = json.loads(path.read_text(encoding="utf8"))
            snap["data"]["history"][0]["cash_after"] += 1.
            path.write_text(json.dumps(snap), encoding="utf8")
            with self.assertRaises(ValueError):
                account().restore(path)

    def test_out_of_sequence_and_invalid_inputs(self):
        a = account()
        for day, close in (("2026-01-06", [200., 250.]), (a.next_date, [0., 250.]),
                           (a.next_date, [200., 249.]), (a.next_date, [200.])):
            with self.assertRaises(ValueError):
                a.recommend(day, close)
        with self.assertRaises(ValueError):
            a.accept_simulated()
        a.recommend(a.next_date, [200., 250.])
        with self.assertRaises(ValueError):
            a.recommend(a.next_date, [200., 250.])
        with self.assertRaises(ValueError):
            a.record_execution([0, 0], fee=-1.)
        a.accept_simulated()
        with self.assertRaises(ValueError):
            a.accept_simulated()

    def test_load_trained_then_correct_and_resume(self):
        path = EXAMPLES/"one_star.yaml"
        m, c = config.load(path)
        with tempfile.TemporaryDirectory() as root:
            training.fit(m, c, 99.8, root, batch_paths=16, validation_paths=32,
                         max_updates=2, seeds=(42, 43), calibration_paths=32, validate_every=1)
            options = dict(strategy="weighted", inner_paths=16, scenario_chunk=7)
            a = Hedger.trained(path, root, **options)
            first = advance(a, [100.])
            self.assertIn(first["action"], ("hold", "parent", "proposal"))
            out = Path(root)/"account.json"
            a.save(out)
            b = Hedger.trained(path, root, **options).restore(out)
            update = dict(as_of=a.next_date, q=[.03], sigma=[.26])
            self.assertEqual(advance(a, [96.], update=update), advance(b, [96.], update=update))

    def test_ready_made_parent_representative(self):
        a = Hedger.representative("11690", strategy="ens")
        initial = list(a.m.issue_closes)
        while a.next_date:
            row = advance(a, initial)
        self.assertEqual(a.day, a.c.call_days[0])
        self.assertEqual(row["event"], "regular")
        self.assertEqual(row["date"], "2019-09-30")
        self.assertEqual(row["payment_date"], "2019-10-02")
        self.assertEqual(row["payout"], 102.6)
        self.assertGreater(sum(r["fee"] for r in a.history), 0.)


if __name__ == "__main__":
    unittest.main()
