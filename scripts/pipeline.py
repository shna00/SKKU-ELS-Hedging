"""신규 ELS를 한 번에 또는 단계별로 실행합니다. 상세 실습과 중단 복구는 docs/STAGES.md를 참조하세요."""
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
        ("all", "가격과 학습부터 교정·집계·시각화까지 순서대로 실행"),
        ("stage1", "가격·앵커·5시드 부모 학습과 무헤지·부모 평가까지만 실행"),
        ("stage2", "Stage 1과 똑같은 외부 경로에서 Weighted BGDH만 실행"),
        ("report", "저장된 두 단계 원장에서 표와 그림을 한 번에 생성"),
        ("aggregate", "경로별 손익과 전체 성과표만 생성"),
        ("plot", "집계한 원장에서 HTML·SVG만 다시 생성"),
        ("status", "최근 저장된 학습·평가 상태 확인"),
        ("resume", "마지막 저장 지점부터 요청한 범위까지 이어서 실행"),
    ):
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument("--run", type=Path, required=True, help="한 상품의 전용 폴더")
        if name in ("all", "stage1", "stage2", "resume"):
            p.add_argument("--device", help="예: cpu 또는 cuda:0. 이어서 실행할 때는 기존 장치가 기본")
        if name in ("all", "stage2", "resume"):
            p.add_argument("--devices", nargs="+", help="Stage 2 병렬 처리 예: cuda:0 cuda:1")
        if name in ("all", "stage1"):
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


def _prepare(args, device, group):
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
    record.update(workflow="split-v1", device=device,
                  contract_sha256=sha(root/"contract.yaml"), python=platform.python_version(),
                  numpy=np.__version__, torch=str(torch.__version__),
                  started_utc=datetime.now(timezone.utc).isoformat(), status="stage1")
    save_json(root/"plan.json", record)
    record["plan_sha256"] = sha(root/"plan.json")
    # 다음 단계로 넘어가기 직전에 프로세스가 종료돼도 처음 요청한 범위를 복원한다.
    record["operation"] = args.task
    if group:
        record["stage2_devices"] = group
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


_ALL = ("stage1", "stage2", "aggregate", "plot")
_CHAINS = {"all": _ALL, "report": _ALL[2:]}
_DONE = {"stage1": "stage1_done", "stage2": "stage2_done",
         "aggregate": "aggregate_done", "plot": "complete", "legacy": "complete"}


def _remaining(record):
    """진행 중이면 해당 단계부터, 완료 기록 직후 끊겼다면 다음 단계부터 재개한다."""
    status = record["status"]
    if status == "complete":
        return ()
    if not record.get("workflow"):
        return ("legacy",)
    current = record.get("failed_stage", status)
    # 이전 단계별 버전은 operation 키 없이 한 명령씩만 실행했다.
    operation = record.get("operation", current.removesuffix("_done"))
    if current == "report":  # split-v1 구버전은 집계와 그림을 한 상태로 기록했다.
        current = "aggregate"
    chain = _CHAINS.get(operation, (operation,))
    for index, task in enumerate(chain):
        if task not in _ALL:
            break
        if current == task:
            return chain[index:]
        if current == _DONE[task]:
            return chain[index+1:]
    raise ValueError("실행 범위와 저장된 단계가 일치하지 않습니다. run.json을 확인하세요.")


def _validate_devices(devices):
    if len(devices) > 1 and any(not d.startswith("cuda:") for d in devices):
        raise ValueError("병렬 장치는 cuda:0 cuda:1 형식으로 지정하세요.")
    if len(set(devices)) != len(devices):
        raise ValueError("같은 장치를 두 번 지정할 수 없습니다.")
    for name in devices:
        if name == "cpu":
            torch.set_num_threads(1)
            continue
        try:
            device = torch.device(name)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"잘못된 장치 이름입니다. {name}") from exc
        if device.type != "cuda" or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"{name} 장치를 사용할 수 없습니다. CPU 실습에는 --device cpu를 사용하세요.")


def _devices(args, record, tasks, operation):
    # all의 두 장치 설정은 구분한다. 보고서만 남았다면 GPU가 없어도 된다.
    single, group = getattr(args, "device", None), getattr(args, "devices", None)
    if group and operation != "all" and (single or "stage2" not in tasks):
        raise ValueError("--devices는 all 또는 Stage 2에서 사용하세요.")
    first = single or record.get("stage1_device", record.get("device"))
    if not first:
        first = group[0] if group else "cpu"
    if "stage1" in tasks or "legacy" in tasks:
        _validate_devices([first])
    if "stage2" in tasks:
        group = group or ([single] if single else record.get("stage2_devices", [first]))
        _validate_devices(group)
    return first, group


def _run_step(root, record, task, device, group):
    if task == "stage1":
        return stages.stage1(root, record, device, _progress)
    if task == "stage2":
        return stages.stage2(root, record, group)
    if task == "legacy":
        return stages.resume_legacy(root, record, device, _progress)
    if task == "aggregate":
        return staged_results.aggregate(root, record)
    if task == "plot":
        return staged_results.plot(root, record)
    raise ValueError("재개할 작업을 확인하세요.")


def execute(args):
    root, request = args.run, args.task
    if request in ("all", "stage1"):
        if root.exists():
            raise FileExistsError(f"폴더가 이미 있습니다. 새 이름 또는 resume --run {root} 를 사용하세요.")
        # Stage 2의 장치 오타도 긴 학습을 시작하기 전에 확인한다.
        first, group = _devices(args, {}, _CHAINS.get(request, (request,)), request)
        _prepare(args, first, group)
    elif not (root/"run.json").is_file():
        raise ValueError(f"{root}/run.json이 없습니다. Stage 1 폴더를 확인하세요.")
    lock = FileLock(str(root/".pipeline.lock"), timeout=0)
    if request == "status":
        record = _checked_record(root)
        try:
            with lock:
                print("실행 잠금 없음 · 마지막 저장 기준")
        except Timeout:
            print("실행 중 · 마지막 저장 기준")
        pending = _remaining(record)
        print("실행 범위", record.get("operation", "기존 방식"),
              "· 남은 단계", " → ".join(pending) or "없음")
        stages.status(root, record)
        return

    # 한 번의 요청이 끝날 때까지 잠금을 유지해 학습과 교정 사이의 중복 배정을 막는다.
    with lock:
        record = _checked_record(root)
        split = record.get("workflow") == "split-v1"
        if request == "resume":
            tasks = _remaining(record)
            if not tasks:
                print("요청한 작업이 이미 완료되었습니다. 추가 계산은 하지 않습니다.")
                return stages.status(root, record)
            operation = record.get("operation", record.get("failed_stage", record["status"]))
        else:
            operation = request
            tasks = _CHAINS.get(request, (request,))
            if request != "all" and record.get("operation") == "all" and _remaining(record):
                raise ValueError(f"중단된 일괄 실행은 resume --run {root} 로 이어가세요.")
        if tasks[0] in ("aggregate", "plot"):
            if split and "stage2_finished" not in record:
                raise ValueError("Stage 2 완료 후 실행하세요. 부모 결과는 stage1/index.html에 있습니다.")
            if not split:
                if record["status"] != "complete":
                    raise ValueError("기존 일괄 실행을 먼저 resume으로 완료하세요.")
                record = stages.legacy_report_inputs(root, record)
        if tasks[0] == "stage2":
            if not split or "stage1_finished" not in record:
                raise ValueError("단계별 Stage 1을 완료한 폴더가 필요합니다.")
            if "stage2_finished" in record and request == "stage2":
                staged_results.collect(root, record)
                print("Stage 2 완료 · 다시 계산하지 않습니다. report 명령으로 결과를 확인하세요.")
                return

        device, group = _devices(args, record, tasks, operation)
        persist = split or tasks == ("legacy",)
        if "stage1" in tasks:
            record["stage1_device"] = device
        if "stage2" in tasks:
            record["stage2_devices"] = group
        print(f'{record["profile"]} · {root} · 마스터 시드 {record["master_seed"]}', flush=True)
        print("실행 순서", " → ".join(tasks), flush=True)
        if record["profile"] == "smoke":
            print("연결 시험입니다. 성능 판단에 사용하지 마세요.", flush=True)
        for task in tasks:
            if persist:
                for key in ("failed_stage", "last_error", "error"):
                    record.pop(key, None)
                record.update(operation=operation, status=task)
                save_json(root/"run.json", record)
            try:
                output = _run_step(root, record, task, device, group)
            except (Exception, KeyboardInterrupt) as exc:
                if persist:
                    record.update(status="incomplete", failed_stage=task, last_error=type(exc).__name__)
                    save_json(root/"run.json", record)
                raise
            if persist:
                record["status"] = _DONE[task]
                save_json(root/"run.json", record)
            print(f"{task} 완료 · {output}", flush=True)
            if task == "stage1" and "stage2" in tasks and len(group) > 1 and device.startswith("cuda"):
                # 부모 프로세스의 유휴 CUDA 캐시를 교정용 자식 프로세스가 사용할 수 있게 한다.
                torch.cuda.empty_cache()
        following = {"stage1": "stage2", "stage2": "report", "aggregate": "plot"}.get(tasks[-1])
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
        command = "resume"
        if args.task in ("report", "aggregate", "plot") and not read(args.run/"run.json").get("workflow"):
            # 기존 scripts.new_product 폴더의 완료 기록에는 보고서 상태를 덮어쓰지 않는다.
            command = args.task
        print(f'중단했습니다. 재개   python3 -B -m scripts.pipeline {command} --run "{args.run}"',
              file=sys.stderr)
        sys.exit(130)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
