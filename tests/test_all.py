"""all의 자동 진행과 개별 명령의 정지 경계를 실제 2자산 CPU 실습으로 확인한다."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import gc
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from els import experiment, staged_results, stages
from els.journal import OrderJournal
from els.metrics import read, save_json, sha
from scripts import pipeline


SPEC = Path(__file__).resolve().parents[1]/"examples"/"two_star.yaml"
START = [str(SPEC), "--smoke", "--seed", "713"]


class AllStages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Windows는 모의 Ctrl+C의 예외 프레임이 경로 파일을 매핑 중이면 삭제를 거부한다.
        self.addCleanup(gc.collect)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.root = Path(tmp.name)/"auto"
        self.manual = Path(tmp.name)/"manual"

    def run_cli(self, task, *options, root=None):
        argv = ["scripts.pipeline", task, *options, "--run", str(root or self.root)]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            pipeline.main()

    def interrupt(self, stage, *command):
        with self.assertRaises(SystemExit) as exc:
            self.run_cli(*(command or ("resume",)))
        self.assertEqual(exc.exception.code, 130)
        record = read(self.root/"run.json")
        self.assertEqual(record["status"], "incomplete")
        self.assertEqual(record["failed_stage"], stage)
        self.assertEqual(record["master_seed"], 713)

    def assert_same_report(self, reference):
        report = reference/"report"
        files = [report/name for name in ("metrics.json", "summary.csv", "paths.csv", "index.html")]
        images = list(report.glob("figures/*.svg"))
        self.assertEqual(len(images), 3)
        for path in files + images:
            other = self.root/"report"/path.relative_to(report)
            self.assertEqual(sha(path), sha(other), str(path))

    def test_all_and_manual_have_identical_reports(self):
        self.run_cli("all", *START, "--devices", "cpu")
        self.assertEqual(read(self.root/"run.json")["status"], "complete")
        # 수동 실행에서는 단계가 끝난 뒤 resume을 한 번 더 해도 다음 작업은 시작되지 않는다.
        for task, module, next_step in (("stage1", stages, "stage2"),
                                        ("stage2", staged_results, "aggregate"),
                                        ("aggregate", staged_results, "plot")):
            with patch.object(module, next_step, side_effect=AssertionError):
                self.run_cli(task, *(START if task == "stage1" else []), root=self.manual)
                self.run_cli("resume", root=self.manual)
            self.assertEqual(read(self.manual/"run.json")["status"], task+"_done")
        self.run_cli("plot", root=self.manual)
        self.assert_same_report(self.manual)

    def test_resume_older_split_report(self):
        self.run_cli("stage1", *START)
        self.run_cli("stage2")
        # 예전 단계별 CLI는 집계와 그림을 report 한 단계로 기록했다.
        path = self.root/"run.json"
        record = read(path)
        record.pop("operation", None)
        record.update(status="incomplete", failed_stage="report")
        save_json(path, record)
        with patch.object(experiment, "simulate", side_effect=AssertionError):
            with patch.object(staged_results.report, "make", side_effect=KeyboardInterrupt):
                self.interrupt("plot")
            with patch.object(staged_results, "aggregate", side_effect=AssertionError):
                self.run_cli("resume")
        self.assertEqual(read(path)["status"], "complete")
        self.assertTrue((self.root/"report/index.html").is_file())

    def test_resume_all_after_four_interruptions(self):
        def stop_fit(phase, **info):
            if phase == "train" and info["issue"].startswith("r") and info["step"] == 1:
                raise KeyboardInterrupt

        with patch.object(pipeline, "_progress", stop_fit):
            self.interrupt("stage1", "all", *START)
        anchor = self.root/"model/anchor/weights.pt"
        stamp = anchor.stat().st_mtime_ns
        decide, days = experiment.WeightedPolicy.act, []

        def stop_order(policy, day, *args, **kwargs):
            days.append(day)
            if len(days) == 4:
                raise KeyboardInterrupt
            return decide(policy, day, *args, **kwargs)

        # 성공한 단계에는 재진입할 수 없도록 잠그고, 매번 resume 한 번으로 다음 단계까지 진행한다.
        with ExitStack() as guards, patch.object(OrderJournal, "interval", 2), \
                patch.object(experiment.WeightedPolicy, "act", stop_order):
            self.interrupt("stage2")
            self.assertEqual(stamp, anchor.stat().st_mtime_ns)
            self.assertTrue((self.root/"stage2/orders/0000000/000000.npz").is_file())
            guards.enter_context(patch.object(stages, "stage1", side_effect=AssertionError))
            guards.enter_context(patch.object(experiment, "train", side_effect=AssertionError))
            with patch.object(staged_results, "save_json", side_effect=KeyboardInterrupt):
                self.interrupt("aggregate")
            self.assertEqual(days[4], 2)  # 0·1일 주문은 재사용하고 미저장 2일부터 다시 교정한다.
            self.assertTrue((self.root/"report/summary.csv").is_file())
            guards.enter_context(patch.object(stages, "stage2", side_effect=AssertionError))
            with patch.object(staged_results.report, "make", side_effect=KeyboardInterrupt):
                self.interrupt("plot")
            guards.enter_context(patch.object(staged_results, "aggregate", side_effect=AssertionError))
            self.run_cli("resume")
            self.assertTrue((self.root/"report/index.html").is_file())
            self.assertEqual(read(self.root/"run.json")["status"], "complete")
            with patch.object(staged_results, "plot", side_effect=AssertionError):
                self.run_cli("resume")
        baseline = self.root.parent/"uninterrupted"
        self.run_cli("all", *START, root=baseline)
        self.assert_same_report(baseline)


if __name__ == "__main__":
    unittest.main()
