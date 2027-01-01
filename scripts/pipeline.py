"""신규 ELS를 단계별로 실행합니다. 상세 실습과 중단 복구는 docs/STAGES.md를 참조하세요."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys

from filelock import FileLock, Timeout
import numpy as np
import torch

from els import stages, staged_results
from els.metrics import atomic, read, save_json, sha
from scripts.new_product import plan, _progress


def parser():
    top = argparse.ArgumentParser(description=__doc__)
    commands = top.add_subparsers(dest="task", required=True)
    for name, description in (
        ("stage1", "가격·앵커·5시드 부모 학습과 무헤지·부모 평가까지만 실행"),
        ("stage2", "Stage 1과 똑같은 외부 경로에서 Weighted BGDH만 실행"),
        ("report", "저장된 두 단계 원장에서 표와 그림을 한 번에 생성"),
        ("aggregate", "경로별 손익과 전체 성과표만 생성"),
        ("plot", "집계한 원장에서 HTML·SVG만 다시 생성"),
        ("status", "최근 저장된 학습·평가 상태 확인"),
        ("resume", "중단된 단계만 이어서 실행"),
    ):
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument("--run", type=Path, required=True, help="한 상품의 전용 폴더")
        if name in ("stage1", "stage2", "resume"):
            p.add_argument("--device", help="예: cpu 또는 cuda:0. 이어서 실행할 때는 기존 장치가 기본")
        if name in ("stage2", "resume"):
            p.add_argument("--devices", nargs="+", help="Stage 2 병렬 처리 예: cuda:0 cuda:1")
        if name == "stage1":
            p.add_argument("contract", type=Path, help="계약과 시장 조건을 담은 YAML 파일")
            p.add_argument("--seed", type=int, help="마스터 시드. 생략하면 새 난수를 기록")
            profile = p.add_mutually_exclusive_group(required=True)
            profile.add_argument("--smoke", action="store_true", help="짧은 연결 시험")
            profile.add_argument("--full", action="store_true", help="정규 학습 예산")
            for flag, dest, label in (
                ("paths", "paths", "외부 평가 경로 수(짝수)"),
                ("inner", "inner_paths", "내부 경로 수(4 이상 짝수)"),
                ("outer", "outer_batch", "외부 묶음 크기(짝수)"),
                ("q", "query_batch", "동시 교정 상태 수"),
                ("chunk", "scenario_chunk", "내부 묶음 크기"),
            ):
                p.add_argument("--"+flag, dest=dest, type=int, help=label)
    return top


def _prepare(args):
    """시드를 한 번만 추첨한다. 원본 YAML을 편집해도 기존 실험은 동결 사본을 사용한다."""
    record = plan(args.seed, smoke=args.smoke)
    opts = record["evaluation"]
    for key in ("paths", "inner_paths", "outer_batch", "query_batch", "scenario_chunk"):
        x = getattr(args, key)
        if x is not None:
            if (x < 1 or (key in ("paths", "inner_paths", "outer_batch") and x % 2)
                    or (key == "inner_paths" and x < 4)):
                raise ValueError(f"잘못된 평가 설정 {key}={x}")
            opts[key] = x
    data = args.contract.read_bytes()
    root = args.run
    root.mkdir(parents=True, exist_ok=False)
    atomic(root/"contract.yaml", lambda f: f.write(data))
    record.update(workflow="split-v1", device=args.device or "cpu",
                  contract_sha256=sha(root/"contract.yaml"), python=platform.python_version(),
                  numpy=np.__version__, torch=str(torch.__version__),
                  started_utc=datetime.now(timezone.utc).isoformat(), status="stage1")
    save_json(root/"plan.json", record)
    record["plan_sha256"] = sha(root/"plan.json")
    save_json(root/"run.json", record)
    return record


def _checked_record(root):
    record = read(root/"run.json")
    if sha(root/"contract.yaml") != record["contract_sha256"]:
        raise ValueError("계약 사본이 바뀌었습니다. 원본을 복원하거나 새 실행 폴더를 쓰세요.")
    if record.get("workflow") == "split-v1":
        frozen = root/"plan.json"
        if sha(frozen) != record["plan_sha256"] or any(
                record.get(k) != v for k, v in read(frozen).items() if k != "status"):
            raise ValueError("동결한 실행 조건 또는 시드가 변경되었습니다.")
    elif record.get("workflow") or record["profile"] not in ("smoke", "full") or any(
            record.get(k) != v for k, v in plan(record["master_seed"], smoke=record["profile"] == "smoke").items()):
        raise ValueError("지원하지 않는 실행 폴더 또는 변경된 시드입니다.")
    return record


def _devices(args, record, task):
    group = getattr(args, "devices", None)
    single = getattr(args, "device", None)
    if group and (single or task != "stage2"):
        raise ValueError("--devices는 Stage 2에서 --device 대신 사용하세요.")
    devices = group or ([single] if single else
                        record.get("stage2_devices", [record["device"]]) if task == "stage2"
                        else [record["device"]])
    if len(devices) > 1 and any(not d.startswith("cuda:") for d in devices):
        raise ValueError("병렬 장치는 cuda:0 cuda:1 형식으로 지정하세요.")
    if len(set(devices)) != len(devices):
        raise ValueError("같은 장치를 두 번 지정할 수 없습니다.")
    for name in devices:
        device = torch.device(name)
        if device.type == "cpu" and name == "cpu":
            torch.set_num_threads(1)
        elif device.type != "cuda" or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"{name} 장치를 사용할 수 없습니다. CPU 실습에는 --device cpu를 사용하세요.")
    return devices


def execute(args):
    root, task = args.run, args.task
    if task == "stage1":
        if root.exists():
            raise FileExistsError(f"폴더가 이미 있습니다. 새 이름 또는 resume --run {root} 를 사용하세요.")
        _devices(args, {"device": "cpu"}, task)
        _prepare(args)
    elif not (root/"run.json").is_file():
        raise ValueError(f"{root}/run.json이 없습니다. Stage 1 폴더를 확인하세요.")
    lock = FileLock(str(root/".pipeline.lock"), timeout=0)
    if task == "status":
        record = _checked_record(root)
        try:
            with lock:
                print("실행 잠금 없음 · 마지막 저장 기준")
        except Timeout:
            print("실행 중 · 마지막 저장 기준")
        stages.status(root, record)
        return
    with lock:
        record = _checked_record(root)
        split = record.get("workflow") == "split-v1"
        if task == "resume":
            if record["status"] in ("complete", "stage1_done", "stage2_done", "aggregate_done"):
                print("이미 완료된 단계입니다. 다음 단계는 별도 명령으로 실행하세요.")
                return stages.status(root, record)
            task = record.get("failed_stage", record["status"]) if split else "legacy"
        if task in ("aggregate", "plot", "report"):
            if split and "stage2_finished" not in record:
                raise ValueError("Stage 2 완료 후 실행하세요. 부모 결과는 stage1/index.html에 있습니다.")
            if not split:
                if record["status"] != "complete":
                    raise ValueError("기존 일괄 실행을 먼저 resume으로 완료하세요.")
                record = stages.legacy_report_inputs(root, record)
        elif task == "stage2":
            if not split or "stage1_finished" not in record:
                raise ValueError("단계별 Stage 1을 완료한 폴더가 필요합니다.")
            if "stage2_finished" in record:
                staged_results.collect(root, record)
                print("Stage 2 완료 · 다시 계산하지 않습니다. report 명령으로 결과를 확인하세요.")
                return
        elif task not in ("stage1", "legacy"):
            raise ValueError("재개할 작업을 확인하세요.")

        compute = task in ("stage1", "stage2", "legacy")
        if compute:
            devices = _devices(args, record, task)
            if task == "stage2":
                record["stage2_devices"] = devices
        persist = split or compute
        if persist:
            for k in ("failed_stage", "last_error", "error"):
                record.pop(k, None)
            record["status"] = task
            save_json(root/"run.json", record)
        print(f'{record["profile"]} · {root} · 마스터 시드 {record["master_seed"]}', flush=True)
        if record["profile"] == "smoke":
            print("연결 시험입니다. 성능 판단에 사용하지 마세요.", flush=True)
        try:
            if task == "stage1":
                output = stages.stage1(root, record, devices[0], _progress)
            elif task == "stage2":
                output = stages.stage2(root, record, devices)
            elif task == "legacy":
                output = stages.resume_legacy(root, record, devices[0], _progress)
            else:
                if task != "plot":
                    output = staged_results.aggregate(root, record)
                if task != "aggregate":
                    output = staged_results.plot(root, record)
        except (Exception, KeyboardInterrupt) as exc:
            if persist:
                record.update(status="incomplete", failed_stage=task, last_error=type(exc).__name__)
                save_json(root/"run.json", record)
            raise
        if persist:
            record["status"] = task+"_done" if task in ("stage1", "stage2", "aggregate") else "complete"
            save_json(root/"run.json", record)
        print(f"{task} 완료 · {output}", flush=True)
        following = {"stage1": "stage2", "stage2": "report", "aggregate": "plot"}.get(task)
        if following:
            print(f'다음 단계   python3 -B -m scripts.pipeline {following} --run "{root}"')


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        execute(args)
    except Timeout:
        cli.error("같은 폴더에서 다른 작업이 실행 중입니다. status로 확인하세요.")
    except KeyboardInterrupt:
        print(f'중단했습니다. 재개   python3 -B -m scripts.pipeline resume --run "{args.run}"',
              file=sys.stderr)
        sys.exit(130)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
