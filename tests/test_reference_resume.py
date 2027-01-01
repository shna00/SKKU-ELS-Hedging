"""대표 8종 full의 중단·재개. 무거운 후보 탐색 대신 고정 주문과 보관 원장을 사용합니다."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from filelock import FileLock

from scripts import reproduce as rp


class ReferenceResume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "full_blocks" / "11690"
        self.args = ["reproduce", "full", "--issue", "11690", "--output", tmp.name]

    def invoke(self, *extra):
        with patch.object(sys, "argv", self.args + list(extra)), \
                patch.object(torch, "set_num_threads"), patch.object(torch, "set_float32_matmul_precision"), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rp.main()

    def test_partial_day_partial_block_and_last_eight_paths(self):
        archived = rp.ref.ledger("11690", "weighted")
        seen = []

        class FakePolicy:
            def __init__(self, *args, **kwargs):
                self.gate_counts = {"decisions": 0}

            def act(self, day, spot, *args, **kwargs):
                seen.append((int(spot[0, 0]), day))
                self.gate_counts["decisions"] += len(spot)
                return spot + day, None

        def rollout(m, c, policy, indices, *, premium):
            spot = indices[:, None].expand(-1, 3).double()
            flags = torch.zeros_like(indices, dtype=torch.bool)
            for day in range(9):
                target, _ = policy.act(day, spot, flags, flags[:, None], spot, cash=indices.double())
                torch.testing.assert_close(target, spot + day)
                if len(seen) == 17 and seen[-1] == (16, 7):
                    raise KeyboardInterrupt
            return {k: torch.from_numpy(v[indices.numpy()]) for k, v in archived.items()}

        ids = np.arange(1000)
        with patch.object(rp.ref, "shocks", return_value=ids), patch.object(rp, "WeightedPolicy", FakePolicy), \
                patch.object(rp.engine, "rollout", side_effect=rollout):
            with self.assertRaises(SystemExit) as stopped:
                self.invoke()
            self.assertEqual(stopped.exception.code, 130)
            self.assertEqual(len(rp.read(self.cache/"state.json")["blocks"]), 1)
            self.assertTrue((self.cache/"orders_001"/"000000.npz").exists())
            with self.assertRaises(FileExistsError):
                self.invoke()
            ids[0] = 1
            with self.assertRaisesRegex(ValueError, "조건"):
                self.invoke("--resume")
            ids[0] = 0
            seen.clear()
            self.invoke("--resume")
            row = rp.read(self.root/"full.json")["11690_weighted"]
            self.assertEqual(seen[0], (16, 8))
            self.assertEqual(seen[-1], (992, 8))
            self.assertTrue(row["passed"])
            self.assertEqual(max(row["max_error"].values()), 0.)
            self.assertEqual((row["actions"], row["regenerated"], row["reused_blocks"]),
                             (9000, 9000-16*17, 1))
            seen.clear()
            self.invoke("--resume")
            self.assertEqual(seen, [])
            (self.cache/"062.npz").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "062.npz"):
                self.invoke("--resume")

    def test_missing_cache_lock_and_invalid_mode(self):
        with self.assertRaises(SystemExit):
            self.invoke("--resume")
        with FileLock(str(self.root/"full.lock")), self.assertRaises(SystemExit):
            self.invoke()
        self.args[1] = "verified"
        with self.assertRaises(SystemExit):
            self.invoke("--resume")
