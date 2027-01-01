"""기업용 단계별 실행. 기존 experiment의 학습·평가 엔진과 저장 형식을 공유한다."""
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

from . import experiment, staged_results as results
from .metrics import atomic, read, save_json, sha


def _now():
    return datetime.now(timezone.utc).isoformat()


def _progress(label):
    start = time.monotonic()

    def show(done, total):
        print(f"{label} · 경로 {done:,}/{total:,} · 이번 실행 {time.monotonic()-start:,.1f}초",
              flush=True)
    return show


def _bank(root, record):
    path = root/"scenario"/"test_paths.npy"
    if sha(path) != record["scenario_sha256"]:
        raise ValueError("Stage 1에서 저장한 평가 경로의 지문이 다릅니다.")
    # 원본 파일은 읽기 전용으로 보존한다. torch는 쓰기 가능한 뷰를 필요로 한다.
    return np.load(path, allow_pickle=False, mmap_mode="c")


def _freeze_bank(root, record, market):
    """계약별 시장 변환 전의 외부 충격을 고정한다. 내부 탐색·검사 난수는 여기에 없다."""
    if "scenario_sha256" not in record:
        opts = record["evaluation"]
        n = opts["paths"]
        path = root/"scenario"/"test_paths.npy"

        def write(stream):
            np.lib.format.write_array_header_1_0(stream, dict(
                descr=np.dtype(np.float64).str, fortran_order=False,
                shape=(n, market.steps, market.dim)))
            for start in range(0, n, 64):
                z = experiment.outer_shocks(market, start, min(n-start, 64),
                                            opts["stream"], opts["seed"])
                stream.write(z.tobytes())
        atomic(path, write)
        record["scenario_sha256"] = sha(path)
        save_json(root/"run.json", record)
    return _bank(root, record)


def _render(bundle):
    m, c = bundle[:2]
    return dict(title=c.issue, gamma=1./float(m.discount[c.T]), lam=m.lam)


def _train(root, record, device, callback):
    spec, folder = root/"contract.yaml", root/"model"
    if (folder/"issuance_price.json").is_file() and (folder/"thresholds.json").is_file():
        return experiment.trained(spec, folder, device)
    return experiment.train(spec, folder, device=device, price_options=record["price"],
                            fit_options=record["fit"], callback=callback)


def stage1(root, record, device, callback):
    print("Stage 1 · 발행가, 앵커, 잔차망 5개, 임계값을 준비합니다.", flush=True)
    bundle = _train(root, record, device, callback)
    record.update(premium=bundle[3], u=bundle[4], gate_u=bundle[5], render=_render(bundle))
    bank = _freeze_bank(root, record, bundle[0])
    folder = root/"stage1"
    experiment.simulate(bundle, **dict(record["evaluation"], strategies=results.PARENTS),
                        bank=bank, output=folder, progress=_progress("Stage 1 · 무헤지와 부모"))
    record["simulation"] = read(folder/"simulation.json")
    record["stage1_finished"] = _now()
    return folder/"index.html"


def _worker(rank, root, devices):
    # 각 GPU가 번호가 겹치지 않는 묶음을 맡는다. 재개 시 GPU 수가 달라도 묶음 번호는 같다.
    record = read(root/"run.json")
    device = devices[rank]
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device) if ":" in device else 0)
    bundle = experiment.trained(root/"contract.yaml", root/"model", device)
    opts = dict(record["evaluation"], strategies=results.CORRECTED)

    def progress(done, total):
        width = opts["outer_batch"]
        block = (done-1)//width + 1
        print(f"Stage 2 · {device} · 묶음 번호 {block}/{(total+width-1)//width} "
              f"· 경로 {(block-1)*width+1}~{done}", flush=True)

    experiment.simulate(bundle, **opts, bank=_bank(root, record), output=root/"stage2",
                        progress=progress, publish=False, journal=True,
                        partition=(rank, len(devices)))


def stage2(root, record, devices):
    # GPU 작업을 시작하기 전에 Stage 1 원장부터 확인한다. 학습 함수는 호출하지 않는다.
    results.collect(root, record, parents_only=True)
    manifest = root/"stage2"/"simulation.json"
    expected = dict(record["simulation"], strategies=list(results.CORRECTED))
    if manifest.exists():
        if read(manifest) != expected:
            raise ValueError("Stage 2의 입력 조건이 Stage 1과 다릅니다.")
    else:
        if manifest.parent.exists() and any(manifest.parent.iterdir()):
            raise ValueError("Stage 2의 simulation.json이 없습니다. 원본을 확인하세요.")
        save_json(manifest, expected)
    print(f"Stage 2 · Weighted BGDH만 평가합니다. 사용 장치 {', '.join(devices)}", flush=True)
    if len(devices) == 1:
        _worker(0, root, devices)
    else:
        torch.multiprocessing.spawn(_worker, args=(root, devices), nprocs=len(devices), join=True)
    results.collect(root, record)
    record["stage2_finished"] = _now()
    return manifest.parent/"blocks"


def resume_legacy(root, record, device, callback):
    """기존 scripts.new_product 실행이 중단된 경우도 원래 시드와 묶음 폴더를 사용한다."""
    bundle = _train(root, record, device, callback)
    record.update(premium=bundle[3], u=bundle[4], gate_u=bundle[5])
    save_json(root/"run.json", record)
    experiment.simulate(bundle, output=root/"evaluation", **record["evaluation"],
                        progress=_progress("기존 일괄 실행"), journal=True)
    record["finished_utc"] = _now()
    return root/"evaluation"/"index.html"


def legacy_report_inputs(root, record):
    """완료된 구버전의 보고서를 읽을 때도 GPU나 모델 복원이 필요 없다."""
    from .config import load
    from .training import _market_id

    m, c = load(root/"contract.yaml", "cpu")
    identity = read(root/"evaluation"/"simulation.json")
    opts = record["evaluation"]
    if (identity["market"] != _market_id(m, c)
            or any(identity[k] != opts[k] for k in ("seed", "stream", "paths", "outer_batch",
                                                    "inner_paths", "strategies"))
            or identity["q"] != opts["query_batch"] or identity["chunk"] != opts["scenario_chunk"]
            or (identity["premium"], identity["u"], identity["gate"]) !=
               (record["premium"], record["u"], record["gate_u"])):
        raise ValueError("기존 실행의 계약과 평가 조건이 일치하지 않습니다.")
    return dict(record, simulation=identity, render=_render((m, c)))


def status(root, record):
    """큰 체크포인트를 역직렬화하지 않고 저장 위치와 작업량을 보여 준다."""
    print(f'프로필 {record["profile"]} · 시드 {record["master_seed"]} · 기록 {record["status"]}')
    if record.get("last_error"):
        print("중단 단계", record.get("failed_stage", "기존 일괄 실행"), "· 사유", record["last_error"])
    model = root/"model"
    for name in ["anchor", *("r"+str(s) for s in record["fit"]["seeds"])]:
        folder = model/name
        if (folder/"trained.json").is_file():
            print(f'  {name} 완료 · 최적 업데이트 {read(folder/"trained.json")["best_step"]}')
        elif (folder/"progress.json").is_file():
            info = read(folder/"progress.json")
            print(f'  {name} {info["phase"]} {info["step"]}/{info["total"]}')
        else:
            print(f"  {name} 대기")
    print("  임계값", "완료" if (model/"thresholds.json").is_file() else "대기")
    opts = record["evaluation"]
    for arm in opts["strategies"]:
        sub = "stage2" if arm == "weighted" else "stage1"
        folder = root/(sub if record.get("workflow") else "evaluation")
        n, width = opts["paths"], opts["outer_batch"]
        done = sum(min(n-k, width) for k in range(0, n, width)
                   if (folder/"blocks"/f"{arm}_{k:07d}.json").is_file())
        print(f"  {arm} 저장 {done:,}/{n:,}경로")
        if arm == "weighted":
            for k in range(0, n, width):
                if (folder/"blocks"/f"weighted_{k:07d}.json").is_file():
                    continue
                parts = sorted((folder/"orders"/f"{k:07d}").glob("*.npz"))
                if parts:
                    with np.load(parts[-1], allow_pickle=False) as data:
                        days = (len(parts)-1)*experiment.OrderJournal.interval + len(data["sizes"])
                    print(f"    경로 {k+1}~{min(k+width,n)} · 주문 결정 {days}회 저장")
    for name in ("stage1/index.html", "report/summary.csv", "report/index.html", "evaluation/index.html"):
        if (root/name).is_file():
            print(root/name)
