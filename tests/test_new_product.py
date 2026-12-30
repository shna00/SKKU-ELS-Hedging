"""기준 가중치, 가격, 원장을 읽지 않는 단일 신규 계약 실험을 점검합니다."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from els import correction, experiment, reference, training
from els.metrics import read, sha
from scripts.new_product import plan, run


SPEC = Path(__file__).resolve().parents[1] / "examples" / "two_star.yaml"


class NewProduct(unittest.TestCase):
    def test_seeds_and_budget(self):
        with patch("scripts.new_product.secrets.randbits", side_effect=[123, 456]):
            a, b = (plan(None, smoke=False) for _ in range(2))
        self.assertEqual(a, plan(123, smoke=False))
        self.assertNotEqual(a["fit"]["seeds"], b["fit"]["seeds"])
        op = a["fit"]
        self.assertEqual(len(op["seeds"]), 5)
        self.assertEqual(len({*op["seeds"], op["anchor_seed"], op["validation_seed"],
                              op["calibration_seed"], a["price"]["seed"], a["evaluation"]["seed"]}), 10)
        self.assertEqual((op["batch_paths"], op["max_updates"], op["validation_paths"],
                          op["calibration_paths"]), (8192, 10000, 65536, 65536))
        self.assertEqual((a["price"]["paths"], a["evaluation"]["paths"],
                          a["evaluation"]["inner_paths"]), (262144, 1000, 8192))
        for bad in (True, -1, 2**63, 3.5):
            with self.assertRaises(ValueError):
                plan(bad, smoke=True)

    def test_fresh_cpu(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp) / "trial"
            with (patch.object(reference, "load", side_effect=AssertionError),
                  patch.object(reference, "ledger", side_effect=AssertionError),
                  patch.object(training, "shocks", wraps=training.shocks) as shocks,
                  patch.object(correction, "dated_bank", wraps=correction.dated_bank) as banks,
                  patch("scripts.new_product.secrets.randbits", return_value=13457)):
                info = run(SPEC, out, smoke=True)
            self.assertEqual(info, read(out / "run.json"))
            self.assertEqual(info["status"], "complete")
            self.assertEqual(sha(SPEC), info["contract_sha256"])
            model, ev = out / "model", out / "evaluation"
            self.assertEqual(read(model / "issuance_price.json")["price"]["seed"], info["price"]["seed"])
            op = info["fit"]
            self.assertEqual(len(list(model.glob("*/weights.pt"))), 6)
            seen = {(call.args[2], call.kwargs["seed"]) for call in shocks.call_args_list}
            self.assertIn(("mv-anchor-train", op["anchor_seed"]), seen)
            self.assertIn((training.EARLY_STREAM, op["validation_seed"]), seen)
            for seed in op["seeds"]:
                self.assertIn(("train", seed), seen)
            for stream in training.STREAMS.values():
                self.assertIn((stream, op["calibration_seed"]), seen)
            ev_seed = info["evaluation"]["seed"]
            self.assertIn(("transfer-outer", ev_seed), seen)
            self.assertEqual({c.args[:2] for c in banks.call_args_list},
                             {(ev_seed, "simulation/A"), (ev_seed, "simulation/B")})
            self.assertEqual(experiment.trained(out / "contract.yaml", model)[3:],
                             (info["premium"], info["u"], info["gate_u"]))
            metrics = read(ev / "metrics.json")
            self.assertEqual({k: v["paths"] for k, v in metrics.items()},
                             {"none": 16, "ens": 16, "weighted": 16})
            self.assertTrue((ev / "index.html").is_file() and (ev / "summary.csv").is_file())
            with self.assertRaises(FileExistsError):
                run(SPEC, out, smoke=True, master_seed=991)
            self.assertEqual(info, read(out / "run.json"))
            replay = Path(tmp) / "replay"
            run(out / "contract.yaml", replay, smoke=True, master_seed=info["master_seed"])
            self.assertEqual(metrics, read(replay / "evaluation" / "metrics.json"))
            self.assertEqual(read(ev / "simulation.json"), read(replay / "evaluation" / "simulation.json"))
