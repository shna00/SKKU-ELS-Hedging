"""공시 지급식·거래 장부·시장 전망과 시간 정렬의 CPU 회귀검사."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
import yaml

from els import calibration, config, engine


ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return yaml.safe_load((ROOT / "examples" / (name + "_star.yaml")).read_text(encoding="utf-8-sig"))


class MarketTests(unittest.TestCase):
    def test_ledger_and_leg_identity(self):
        for name, d in (("one", 1), ("two", 2), ("four", 4)):
            m, c = config.load(example(name))
            z = torch.randn(128, m.steps, d, generator=torch.Generator().manual_seed(312))
            leg = engine.price_samples(m, c, z)
            total = sum(v for k, v in leg.items() if k != "whole")
            torch.testing.assert_close(total, leg["whole"], atol=1e-12, rtol=0)
            book = engine.rollout(m, c, None, z, premium=101.)
            torch.testing.assert_close(101. - leg["whole"], book["discounted_pnl"], atol=1e-12, rtol=0)
            self.assertEqual(book["turnover"].max(), 0.)
            self.assertEqual(m.dim, d)
            json.dumps(m.snapshot, allow_nan=False)
            json.dumps(c.terms, allow_nan=False)

    def test_knock_in_inequality_and_closed_asset(self):
        data = example("two")
        m, c = config.load(data)
        self.assertFalse(c.is_hit(.92))
        data["product"]["ki_comparison"] = "at_or_below"
        data["calendar"] = {"dates": m.dates, "open_masks": [[True, True] for day in m.dates]}
        data["calendar"]["open_masks"][1][1] = False
        m, c = config.load(data)
        self.assertTrue(c.is_hit(.92))
        self.assertFalse(c.hedge_days[1])
        # 제2자산이 휴장인 첫날의 70은 제외하고 이튿날의 92로 KI를 판정한다.
        path = m.q.new_tensor([[[99., 70.], [98., 92.], [99., 99.]]])
        _, hit, _ = c.segment_states(path, 0, torch.tensor([False]), c.initial_eligibility(1))
        self.assertEqual(hit.tolist(), [[False, True, True]])
        statuses = c.event(c.T, m.q.new_tensor([.94, .94, .99]),
                           torch.tensor([False, True, True]), c.initial_eligibility(3))
        self.assertEqual(statuses.tolist(), [3, 4, 3])

    def test_lizard_priority_expiry_and_multiple_flags(self):
        spec = example("one")
        spec["product"]["schedule"][:-1] = [
            dict(date=f"2026-01-0{j}", barrier=1., amount=101.,
                 lizard_barrier=.91, lizard_amount=100.) for j in range(6, 10)]
        m, c = config.load(spec)
        self.assertEqual(c.lz_dim, 4)
        flags = c.initial_eligibility(3).clone()
        flags[2] = False
        kind = c.event(1, m.q.new_tensor([1., .96, .96]), torch.zeros(3, dtype=torch.bool), flags)
        self.assertEqual(kind.tolist(), [1, 2, 0])
        self.assertEqual(c.expire(flags, 1)[0].tolist(), [False, True, True, True])

    def test_liquidation_and_dates(self):
        class Fixed:
            def act(self, d, spot, *args, **kwargs):
                return torch.ones_like(spot), None
        m, c = config.load(example("four"))
        z = torch.ones(1, m.steps, 4, dtype=torch.float64)
        price = m.path_segment(torch.full((1, 4), 100.), z, 0)[0]
        t = c.call_days[0]
        ledger = engine.rollout(m, c, Fixed(), z, premium=100.)
        self.assertEqual(ledger["redemption_day"].item(), t)
        self.assertEqual(ledger["event_code"].item(), 1)
        fees = 100 * m.fee.sum() + m.discount[t] * (m.fee * price[t-1]).sum()
        self.assertAlmostEqual(ledger["discounted_fees"].item(), fees.item(), 12)
        cash = 100 - 4 * 100 - fees + price[t-1].sum() * m.discount[t]
        for i in range(t):
            cash += m.dividend(price[i], i).sum() * m.discount[i+1]
        pv = cash - c.call_amounts[t] * m.df_date("2026-01-13")
        self.assertAlmostEqual(ledger["discounted_pnl"].item(), pv.item(), 11)

    def test_custom_coupons_and_ratios(self):
        spec = example("one")
        spec["product"]["annual_coupon"] = .05
        del spec["product"]["schedule"][0]["amount"]
        spec["product"]["reference_date"] = "2026-01-02"
        spec["product"]["reference_prices"] = [120.]
        spec["product"]["initial_low"] = .7
        m, c = config.load(spec)
        self.assertAlmostEqual(c.call_amounts[4], 100 * (1 + .05 * 4 / 365))
        self.assertEqual(c.initial_low, .7)
        self.assertAlmostEqual(c.ratios(m.q.new_tensor([100.])).item(), 100 / 120)
        self.assertNotIn("amount", spec["product"]["schedule"][0])

    def test_forecast_and_refresh(self):
        spec = example("two")
        base, _ = config.load(spec)
        spec["forecast"] = [dict(as_of=base.dates[0], from_date=base.dates[3], q=[.03, .04],
                                 mu=[.06, .07], sigma=[.35, .31], corr=[[1, 0], [0, 1]])]
        m, c = config.load(spec)
        self.assertEqual(m.measure, "physical")
        self.assertTrue(torch.equal(m.sigmas[:3], base.sigmas[:3]))
        q, cq = config.risk_neutral(m, c)
        self.assertEqual(q.measure, "risk_neutral")
        torch.testing.assert_close(q._drift / q.dt[:,None] + .5*q.sigmas.square(),
                                   q.forwards[:, None] - q.qs)
        self.assertTrue(torch.equal(q._factors[3], torch.eye(2)))
        changed, cc = config.refresh(m, c, 5, dict(as_of=m.dates[5], mu=None, sigma=[.18, .19],
                                                  zero_curve={"tenors": [1.], "rates": [.12]}))
        self.assertEqual(changed.measure, "risk_neutral")
        self.assertEqual(changed.sigmas[-1].tolist(), [.18, .19])
        self.assertAlmostEqual(m.sigmas[-1, 0].item(), .35)
        torch.testing.assert_close(changed._drift[:5], m._drift[:5], atol=2e-14, rtol=0)
        torch.testing.assert_close(changed.discount[:6], m.discount[:6], atol=2e-14, rtol=0)
        self.assertAlmostEqual(cc.pay_df[4], m.discount[5].item() * np.exp(-.12 / 365))
        self.assertAlmostEqual(cc.pay_df[cc.T], m.discount[5].item() * np.exp(-.12 * 8 / 365))
        with self.assertRaises(ValueError):
            config.refresh(m, c, 1, {"as_of": m.dates[2]})
        with self.assertRaises(ValueError):
            config.risk_neutral(changed, cc)
        with self.assertRaises(ValueError):
            engine.rollout(changed, cc, None, torch.zeros(1, m.steps, m.dim))
        with self.assertRaises(ValueError):
            changed.path_segment(torch.ones(1, m.dim), torch.zeros(1, 1, m.dim), 4)
        with self.assertRaises(ValueError):
            config.refresh(changed, cc, 6, dict(as_of=m.dates[6], calibration={"order": ["B", "A"]}))
        spec["forecast"][0]["as_of"] = m.dates[1]
        with self.assertRaises(ValueError):
            config.load(spec)

    def test_input_validation(self):
        for section, key, value in [
            ("product", "reference_prices", [0, 100]), ("trading", "execution", "t_plus_one"),
            ("market", "corr", [[1, .5], [1, 1]]), ("market", "corr", [[1, 1], [1, 1]]),
            ("market", "sigma", [1]), ("market", "as_of", "2026-01-06"),
            ("market", "zero_curve", {"tenors": [.01], "rates": [.01]}),
            ("trading", "proportional_cost_bps", -3), ("market", "dummy_field", 3)
        ]:
            with self.subTest(key=key, value=value):
                data = example("two")
                data[section][key] = value
                with self.assertRaises(ValueError):
                    config.load(data)

    def test_sba_calibration_guard(self):
        dates = pd.bdate_range("2025-05-01", "2026-01-09")
        shocks = np.random.default_rng(2).normal(0, .01, (len(dates), 2))
        closes = pd.DataFrame(100 * np.exp(shocks.cumsum(0)), index=dates, columns=["A", "B"])
        yields = closes * 0 + .02
        cd = pd.Series([.024, .99], index=["2025-12-01", "2026-01-01"])
        swaps = pd.DataFrame({"1Y": .025, "2Y": .031}, index=dates)
        day = "2026-01-05"
        original = calibration.calibrate(day, closes, dates, yields, cd, swaps)
        for frame in (closes, yields, swaps):
            frame.loc[day:] = np.nan
        self.assertEqual(calibration.calibrate(day, closes, dates, yields, cd, swaps), original)
        self.assertEqual(original["calibration"]["cd_date"], "2025-12-01")
        self.assertEqual(original["calibration"]["assets"]["B"]["last_close"], "2026-01-02")
        self.assertEqual(original["calibration"]["overlap_days"], [[120,120], [120,120]])
        x = example("two")
        x["market"].update(original)
        config.load(x)
        with self.assertRaises(ValueError):
            calibration.calibrate(day, closes, dates, yields, cd, swaps.loc[:"2025-11-01"])

    def test_par_swap_curve(self):
        curve = calibration.bootstrap(.02, {1: .025, "2Y": .031, "5Y": .042})
        for year, rate in [(1,.025),(2,.031),(5,.042)]:
            dfs = np.exp(np.interp(np.arange(1, 4*year+1)/4, curve["tenors"], curve["log_discounts"]))
            self.assertAlmostEqual(rate/4 * dfs.sum() + dfs[-1], 1., 12)


if __name__ == "__main__":
    unittest.main()
