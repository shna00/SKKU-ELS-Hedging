"""발행 조건 한 벌로 가격 산출부터 Weighted BGDH 평가까지 처음부터 계산합니다.

저장소 루트에서 실행하는 짧은 예시
    python -B -m scripts.new_product examples/two_star.yaml --smoke --output runs/fresh_demo

기존 폴더는 빈 폴더라도 재사용하지 않습니다. 자세한 사용법은 docs/NEW_PRODUCT.md 참조.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import secrets
import sys

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from els import experiment
from els.metrics import save_json, seed_for, sha


def plan(master_seed, *, smoke):
    """마스터 시드 하나로 모든 난수 계통을 재구성합니다."""
    if master_seed is None:
        master_seed = secrets.randbits(63)
    if type(master_seed) is not int or not 0 <= master_seed < 2**63:
        raise ValueError("마스터 시드는 0 이상 2^63 미만의 정수여야 합니다.")

    # 역할별로 난수를 분리합니다. 초기화에 사용하는 PyTorch 시드도 31비트에서 구별합니다.
    used = set()

    def draw(label):
        index = 0
        while True:
            seed = seed_for("new-product-v1", master_seed, label, index) % (2**31 - 1)
            if seed not in used:
                used.add(seed)
                return seed
            index += 1

    price = dict(method="monte_carlo", seed=draw("price"), paths=2048 if smoke else 262144,
                 batch=1024 if smoke else 4096, stream="issue-price")
    fit = dict(anchor_seed=draw("anchor"), seeds=[draw(f"residual-{i}") for i in range(5)],
               validation_seed=draw("validation"), calibration_seed=draw("calibration"),
               batch_paths=32 if smoke else 8192, max_updates=2 if smoke else 10000,
               validation_paths=64 if smoke else 65536, calibration_paths=64 if smoke else 65536,
               validate_every=1 if smoke else None, min_updates=1000, patience=6)
    # 이 시드 아래 외부 경로, 교정 후보 A, 독립 검사 B가 서로 다른 난수 이름을 씁니다.
    evaluation = dict(seed=draw("evaluation"), stream="fresh-test", strategies=["none", "ens", "weighted"],
                      paths=16 if smoke else 1000, outer_batch=16, inner_paths=64 if smoke else 8192,
                      query_batch=8 if smoke else 2, scenario_chunk=64 if smoke else 2048)
    return dict(master_seed=master_seed, profile="smoke" if smoke else "full",
                price=price, fit=fit, evaluation=evaluation)


def _progress(phase, **info):
    step, total = info["step"], info["total"]
    if phase == "validation" and info["eval_step"] != info["eval_total"]:
        return
    if step <= 1 or step == total or step % 100 == 0 or phase == "validation":
        print(f'{info["issue"]} · {phase} · {step}/{total}', flush=True)


def run(spec, output, *, smoke, master_seed=None, device="cpu"):
    """새 실행 전용입니다. 검증 최적 가중치도 이번 실행 폴더 안에서만 선택합니다."""
    record = plan(master_seed, smoke=smoke)
    source, root = Path(spec), Path(output)
    data = source.read_bytes()
    # 출력 폴더 생성에 성공한 프로세스만 다음 단계로 진행합니다.
    root.mkdir(parents=True, exist_ok=False)
    snapshot = root / "contract.yaml"
    snapshot.write_bytes(data)
    record.update(device=device, contract_sha256=sha(snapshot), python=platform.python_version(),
                  numpy=np.__version__, torch=str(torch.__version__),
                  started_utc=datetime.now(timezone.utc).isoformat(), status="training")
    save_json(root / "run.json", record)
    print(f'실행 {root} · {record["profile"]} · 마스터 시드 {record["master_seed"]}', flush=True)
    if smoke:
        print("소규모 연결 시험입니다. 성과 판단에 사용하지 마세요.", flush=True)
    try:
        bundle = experiment.train(snapshot, root / "model", device=device,
                                  price_options=record["price"], fit_options=record["fit"],
                                  callback=_progress)
        record.update(status="evaluation", premium=bundle[3], u=bundle[4], gate_u=bundle[5])
        save_json(root / "run.json", record)
        experiment.simulate(bundle, output=root / "evaluation", **record["evaluation"],
                            progress=lambda n, total: print(f"평가 · {n}/{total}", flush=True))
    except (Exception, KeyboardInterrupt) as exc:
        record.update(failed_stage=record["status"], status="incomplete", error=type(exc).__name__)
        save_json(root / "run.json", record)
        raise
    record.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
    save_json(root / "run.json", record)
    print("결과", root / "evaluation" / "index.html")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path, help="한 계약의 입력 YAML")
    parser.add_argument("--output", required=True, type=Path, help="아직 존재하지 않는 새 결과 폴더")
    parser.add_argument("--device", default="cpu", help="cpu 또는 cuda:0 등")
    parser.add_argument("--seed", type=int, help="생략하면 매번 새로 생성하여 run.json에 기록")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="단기 계약으로 연결 시험")
    mode.add_argument("--full", action="store_true", help="정규 예산으로 학습 및 평가")
    args = parser.parse_args()
    try:
        if args.device == "cpu":
            torch.set_num_threads(1)
        run(args.contract, args.output, smoke=args.smoke, master_seed=args.seed, device=args.device)
    except FileExistsError as exc:
        parser.error(f"이미 존재하는 폴더입니다. 기존 결과를 보존하고 새 이름을 지정하세요. {exc.filename}")
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
