"""두 회차를 독립적으로 결산하는 경로·주문 재현기의 회귀 검사."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts import reproduce as rp


class TestReplay(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.issue = "11690"
        self.repeat = self.out / "repeat"
        (self.repeat / "ledger").mkdir(parents=True)
        self.prefix = self.repeat / "ledger" / f"{self.issue}_orders.npz"
        self.blocks = np.tile([1, 2, 8, 4096, 0], (63, 1))
        self.blocks[:, 4] = np.minimum(1000, np.arange(1, 64)*16)
        self.blocks[-1, 2:4] = (4, 2048)
        self.contract = SimpleNamespace(T=3, hedge_days=(True, False, True))

    def test_prefix_alignment_and_last_partial_block(self):
        orders = np.arange(3000).reshape(1000, 3)/1000
        np.savez(self.prefix, blocks=self.blocks, orders=orders)
        with patch.object(rp.ref, "sample_root", return_value=self.repeat, create=True) as root, \
             patch.object(rp.ref, "ledger", return_value={"redemption_day": np.full(1000, 3)}) as ledger:
            table, mask = rp.targets(self.issue, self.contract, True, "repeat")
            root.assert_called_once_with("repeat")
            ledger.assert_called_once_with(self.issue, "ens", "repeat")
            np.testing.assert_array_equal(table[0], orders)
            self.assertTrue(np.isnan(table[1:]).all())
            self.assertEqual(mask.sum(), 2000)
            self.assertFalse(mask[1].any())
            self.blocks[-1, 4] -= 1
            np.savez(self.prefix, blocks=self.blocks, orders=orders)
            with self.assertRaises(ValueError):
                rp.targets(self.issue, self.contract, True, "repeat")

    def test_full_recomputes_without_orders_or_saved_redemption_dates(self):
        # blocks만 제공하면 주문 파일이나 상환일에 의존할 경우 테스트가 실패합니다.
        np.savez(self.prefix, blocks=self.blocks)
        replayed = []

        def rollout(m, c, policy, shocks, *, premium):
            replayed.append((policy.query_batch, policy.scenario_chunk, len(shocks)))
            policy.gate_counts = dict(decisions=len(shocks))
            return {"discounted_pnl": shocks}

        def check(i, arm, book, sample):
            self.assertEqual((i, arm, sample), (self.issue, "weighted", "repeat"))
            np.testing.assert_array_equal(book["path_id"], book["discounted_pnl"])
            return {"passed": True}

        meta = dict(phase="simulation", seed=42, inner=8192, gate_inner=8192, u=1., gate_u=2.)
        with patch.object(rp.ref, "sample_root", return_value=self.repeat, create=True), \
             patch.object(rp.ref, "load", return_value=(None, self.contract, None, 100., 1., 2.)), \
             patch.object(rp.ref, "shocks", return_value=np.arange(1000)) as shocks, \
             patch.object(rp.ref, "ledger", side_effect=AssertionError), \
             patch.object(rp, "read", return_value=meta), patch.object(rp, "Parent"), \
             patch.object(rp, "WeightedPolicy", side_effect=lambda *a, **kw: SimpleNamespace(**kw)) as policy, \
             patch.object(rp.engine, "rollout", side_effect=rollout), patch.object(rp, "checkbook", side_effect=check):
            result = rp.run_weighted(self.issue, "cpu", "full", 1, 1, self.out, "repeat")
            shocks.assert_called_once_with("repeat")
            self.assertEqual(policy.call_count, 63)
            self.assertEqual(replayed, [(8, 4096, 16)]*62 + [(4, 2048, 8)])
            self.assertEqual(result["regenerated"], 1000)

    def test_tolerance_failure_is_reported(self):
        original = rp.ref.ledger(self.issue)
        simulated = {k: v.copy() for k, v in original.items()}
        simulated["discounted_pnl"][19] += .002
        with patch.object(rp.ref, "sample_root", return_value=rp.ref.REF, create=True), \
             patch.object(rp.ref, "ledger", return_value=original) as ledger:
            result = rp.checkbook(self.issue, "weighted", simulated, "repeat")
            ledger.assert_called_once_with(self.issue, "weighted", "repeat")
            self.assertFalse(result["passed"])
            self.assertEqual(result["failed_path_ids"], [19])
            self.assertEqual(result["failed_blocks"], [1])

    def test_both_writes_separate_reports_even_if_one_fails(self):
        def run(i, device, mode, q, chunk, folder, sample, export):
            return dict(sample=sample, passed=sample == "repeat",
                        max_error={"discounted_pnl": 0.}, metric_error={"mse": 0.})

        args = ["reproduce", "verified", "--sample", "both", "--issue", self.issue,
                "--output", str(self.out)]
        with patch.object(sys, "argv", args), patch.object(rp, "run_weighted", side_effect=run), \
             patch.object(torch, "set_num_threads"), patch.object(torch, "set_float32_matmul_precision"), \
             redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "original"):
            rp.main()
        for folder, sample in ((self.out, "original"), (self.repeat, "repeat")):
            data = rp.read(folder / "verified.json")
            self.assertEqual(data[self.issue + "_weighted"]["sample"], sample)
