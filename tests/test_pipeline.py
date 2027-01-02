"""신규 상품을 단계별로 중단시킨 뒤, 같은 시드의 연속 실행과 숫자·파일을 대조한다."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from filelock import FileLock, Timeout
import numpy as np
import torch

from els import experiment, stages, training
from els.journal import OrderJournal
from els.metrics import read, sha
from scripts import new_product, pipeline


BASE = Path(__file__).resolve().parents[1]
SPEC = BASE/"examples"/"two_star.yaml"


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"split"
        self.old = Path(tmp.name)/"one"
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        stdout = redirect_stdout(io.StringIO())
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)

    def call(self, task, *args, root=None):
        cli = pipeline.parser()
        pipeline.execute(cli.parse_args([task, "--run", str(root or self.root), *map(str, args)]))

    def start(self, *args):
        self.call("stage1", SPEC, "--smoke", "--seed", 713, *args)

    def test_stop_training_stop_orders_resume_and_offline_report(self):
        new_product.run(SPEC, self.old, smoke=True, master_seed=713)
        # 모의 Ctrl+C 직전에 학습 재개 파일과 최적 가중치가 저장되어 있어야 한다.
        def interrupt(phase, **info):
            if info["issue"].startswith("r") and phase == "train" and info["step"] == 1:
                raise KeyboardInterrupt

        with patch.object(pipeline, "_progress", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        self.assertEqual(read(self.root/"run.json")["failed_stage"], "stage1")
        stamp = (self.root/"model/anchor/weights.pt").stat().st_mtime_ns
        with patch.object(experiment, "WeightedPolicy", side_effect=AssertionError):
            self.call("resume")
        self.assertEqual(stamp, (self.root/"model/anchor/weights.pt").stat().st_mtime_ns)
        self.assertEqual(set(read(self.root/"stage1/metrics.json")), {"none", "ens"})
        self.assertFalse((self.root/"stage2").exists())
        for path in (self.old/"model").glob("*/weights.pt"):
            model = training.load_pt(path)["model"]
            recovered = training.load_pt(self.root/"model"/path.parent.name/path.name)["model"]
            for key in model:
                self.assertTrue(torch.equal(model[key], recovered[key]))

        real = experiment.WeightedPolicy.act
        seen = []

        def stop(policy, day, *args, **kwargs):
            seen.append(day)
            if len(seen) == 4:
                raise KeyboardInterrupt
            return real(policy, day, *args, **kwargs)

        with patch.object(experiment, "train", side_effect=AssertionError), \
                patch.object(experiment.WeightedPolicy, "act", stop), \
                patch.object(OrderJournal, "interval", 2), \
                patch.object(experiment, "outer_shocks", side_effect=AssertionError):
            with self.assertRaises(KeyboardInterrupt):
                self.call("stage2")
            self.assertEqual(read(self.root/"run.json")["failed_stage"], "stage2")
            self.assertTrue((self.root/"stage2/orders/0000000/000000.npz").exists())
            self.call("status")
            self.call("resume")
            self.assertEqual(seen[4], 2)
        self.assertEqual(len(list((self.root/"stage2/blocks").glob("*.npz"))), 1)
        self.assertFalse((self.root/"report").exists())
        self.assertTrue((self.root/"stage1/index.html").is_file())
        with patch.object(experiment, "trained", side_effect=AssertionError), \
                patch.object(experiment, "simulate", side_effect=AssertionError):
            self.call("aggregate")
            self.assertFalse((self.root/"report/index.html").exists())
            self.assertEqual(sha(self.root/"report/summary.csv"), sha(self.old/"evaluation/summary.csv"))
            written = (self.root/"report/summary.csv").stat().st_mtime_ns
            self.call("plot")
            self.assertEqual(written, (self.root/"report/summary.csv").stat().st_mtime_ns)
            self.call("report")
            self.call("report", root=self.old)
        for name in ("metrics.json", "summary.csv", "index.html"):
            self.assertEqual(sha(self.root/"report"/name), sha(self.old/"evaluation"/name))
            self.assertEqual(sha(self.root/"report"/name), sha(self.old/"report"/name))
        self.assertEqual(len(list((self.root/"report/figures").glob("*.svg"))), 3)
        for image in (self.root/"report/figures").glob("*.svg"):
            self.assertEqual(ET.parse(image).getroot().tag, "{http://www.w3.org/2000/svg}svg")

    def test_resume_boundaries_and_old_report(self):
        # 예외 처리 전 강제 종료되더라도 완료된 단계는 다시 실행하지 않는다.
        def pending(status, **state):
            return pipeline._remaining(dict(workflow="split-v1", status=status, **state))

        self.assertEqual(pending("stage1_done", operation="all"), ("stage2", "aggregate", "plot"))
        self.assertEqual(pending("stage2", operation="all"), ("stage2", "aggregate", "plot"))
        self.assertEqual(pending("aggregate_done", operation="report"), ("plot",))
        self.assertEqual(pending("stage1_done"), ())
        self.assertEqual(pending("incomplete", failed_stage="report"), ("aggregate", "plot"))
        self.assertEqual(pending("report"), ("aggregate", "plot"))
        with self.assertRaises(ValueError):
            pending("broken", operation="all")

    def test_all_device_assignment_before_creation(self):
        args = ["all", str(SPEC), "--smoke", "--run", str(self.root)]
        with self.assertRaises(ValueError):
            self.call("all", SPEC, "--smoke", "--device", "cpu", "--devices", "cuda:0", "cuda:0")
        self.assertFalse(self.root.exists())
        with patch.object(torch.cuda, "device_count", return_value=2):
            opts = pipeline.parser().parse_args(args+["--devices", "cuda:0", "cuda:1"])
            both = ["cuda:0", "cuda:1"]
            self.assertEqual(pipeline._devices(opts, {}, pipeline._ALL, "all"), ("cuda:0", both))
            opts.device = "cuda:1"
            self.assertEqual(pipeline._devices(opts, {}, pipeline._ALL, "all"), ("cuda:1", both))
        # 2차 교정 이후 CPU 환경으로 옮겨도 저장된 GPU 장치에 접근하지 않는다.
        with patch.object(torch.cuda, "device_count", side_effect=AssertionError):
            state = dict(device="cuda:0", stage2_devices=both)
            resume = pipeline.parser().parse_args(["resume", "--run", str(self.root)])
            pipeline._devices(resume, state, ("plot",), "all")

    def test_inputs_and_incomplete_reports(self):
        self.start()
        with self.assertRaises(FileExistsError):
            self.start()
        with self.assertRaises(ValueError):
            self.call("report")
        with FileLock(str(self.root/".pipeline.lock")), self.assertRaises(Timeout):
            self.call("stage2")
        with self.assertRaises(ValueError):
            self.call("stage2", "--devices", "cuda:0", "cuda:0")
        bank = self.root/"scenario/test_paths.npy"
        raw = bank.read_bytes()
        bank.write_bytes(raw + b"x")
        with self.assertRaisesRegex(ValueError, "지문"):
            self.call("stage2")
        bank.write_bytes(raw)
        self.call("resume")
        block = next((self.root/"stage2/blocks").glob("*.npz"))
        meta = block.with_suffix(".json")
        actual = meta.read_bytes()
        meta.write_bytes(next((self.root/"stage1/blocks").glob("*.json")).read_bytes())
        with self.assertRaisesRegex(ValueError, "조건 또는 전략"):
            self.call("report")
        meta.write_bytes(actual)
        block.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "묶음"):
            self.call("report")
        (self.root/"contract.yaml").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "계약"):
            self.call("resume")

    def test_partition_resume_and_short_last_block(self):
        self.start("--paths", 18, "--outer", 8)
        # 같은 CPU에서 두 작업자의 경로 분할 규칙을 시험한다.
        stages._worker(0, self.root, ["cpu", "cpu"])
        blocks = self.root/"stage2/blocks"
        before = {p: p.stat().st_mtime_ns for p in blocks.glob("*.npz")}
        self.assertEqual(len(before), 2)
        self.call("stage2")
        self.assertTrue(all(p.stat().st_mtime_ns == t for p, t in before.items()))
        self.call("report")
        r = read(self.root/"run.json")
        bundle = experiment.trained(self.root/"contract.yaml", self.root/"model")
        expected = experiment.simulate(bundle, **r["evaluation"])
        with np.load(self.root/"report/ledger.npz", allow_pickle=False) as z:
            for arm, ledger in expected.items():
                for field, values in ledger.items():
                    np.testing.assert_array_equal(values, z[arm+"_"+field])

    def test_legacy_interruption_uses_recorded_seeds(self):
        with patch.object(experiment, "simulate", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                new_product.run(SPEC, self.old, smoke=True, master_seed=713)
        with patch.object(experiment, "train", side_effect=AssertionError):
            self.call("resume", root=self.old)
        self.assertEqual(read(self.old/"run.json")["status"], "complete")
        self.assertEqual(read(self.old/"run.json")["master_seed"], 713)
        self.assertTrue((self.old/"evaluation/index.html").is_file())


if __name__ == "__main__":
    unittest.main()
