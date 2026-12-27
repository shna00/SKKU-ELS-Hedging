"""신뢰하는 연구 원본을 별도로 보유할 때 사용하는 CPU 대조 검사.

프로젝트 루트에서 python -B scripts/verify_training_source.py --source ../els8_ensemble_20261224
원본 네트워크와 새 네트워크의 모든 텐서, 가격 원장, 기울기, Adam 갱신을 비교한다.
학습 이력 전체를 재실행하는 검사가 아니며 지정한 경로의 소스 코드를 직접 실행한다.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from els import engine, fast, models, training
from els.metrics import save_json, sha


def error(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("모양 또는 자료형 불일치")
    return (x.detach().double() - y.detach().double()).abs().max().item()


def max_error(left, right):
    if left.keys() != right.keys():
        raise ValueError("가중치 또는 원장 키 불일치")
    return max(error(x, right[k]) for k, x in left.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"validation"/"training_parity.json")
    args = parser.parse_args()
    # 연구 원본 안에 바이트코드 캐시를 남기지 않는다. 원본 학습기의 저장 함수는 호출하지 않는다.
    sys.dont_write_bytecode = True
    source = args.source.resolve(strict=True)
    sys.path.insert(0, str(source))
    import fast as old_fast
    import fit
    import study
    if Path(fit.__file__).resolve().parent != source:
        raise ImportError("지정한 원본 경로에서 불러오지 못했습니다.")
    torch.set_num_threads(2)
    results = []
    n = 8
    for issue in study.ISSUES:
        m, c = engine.load(issue, "cpu")
        anchor = models.Policy("anchor", None)
        for job in [issue+"_anchor", *study.members(issue)]:
            kind = study.kind(job)
            seed = study.job_seed(job)
            old_m, old_c, old = study.setup(job, "cpu")
            new = (anchor if kind == "anchor"
                   else models.Policy("res", m.cap, anchor, seed=seed))
            delta = {"initialization": max_error(old.state_dict(), new.state_dict())}
            # 각 시드의 실제 최적 체크포인트에서 새 난수 4쌍으로 1회 갱신을 비교한다.
            saved, _ = study.saved(job)
            if kind == "res":
                anchor.load_state_dict(study.saved(issue+"_anchor")[0]["model"])
            new.load_state_dict(saved["model"])
            old.load_state_dict(saved["model"])
            tag = ("transfer-audit", job)
            a = study.shocks(n, *tag, seed=seed)
            b = training.shocks(m, n, *tag, seed=seed)
            if not np.array_equal(a, b):
                raise ValueError("대칭 난수가 다릅니다.")
            z = torch.from_numpy(a)
            premium = study.price(job)
            delta["ledger"] = max_error(
                old_fast.evaluate_batch(old_m, old_c, old, z, premium),
                fast.evaluate_batch(m, c, new, z, premium))
            # 기존 학습기와 새 학습기의 실제 Adam 설정을 비교한다.
            old_trainer = fit.Trainer(job, "cpu", lambda *a, **kw: None)
            old_trainer.net.load_state_dict(saved["model"])
            new_trainer = training.Trainer(
                m, c, new, premium, args.output.parent/job,
                dict(seed=seed, options={"batch_paths": n, "validation_paths": n, "max_updates": 2}),
                lambda *a, **kw: None)
            before, after = [], []
            for module, trainer in ((fit, old_trainer), (training, new_trainer)):
                if kind == "res":
                    trainer.u.data.fill_(saved["u"])
                module.gradient(trainer.market, trainer.contract, trainer.net, z, premium, trainer.u)
                params = module.trainable(trainer.net) + ([] if trainer.u is None else [trainer.u])
                before.append(torch.cat([p.grad.detach().flatten().double() for p in params]))
                trainer.opt.step()
                after.append(torch.cat([p.detach().flatten().double() for p in params]))
            delta["gradient"] = error(*before)
            delta["adam_step"] = error(*after)
            if any(e != 0 for e in delta.values()):
                raise ValueError(f"{job}: {delta}")
            results.append(dict(job=job, paths=n, maximum_absolute_error=delta))
            if kind == "anchor":
                anchor.load_state_dict(saved["model"])
        print(issue, "OK", flush=True)
    save_json(args.output, dict(
        torch_version=str(torch.__version__), numpy_version=np.__version__, device="cpu",
        issue_count=len(study.ISSUES), models=len(results), pairs_per_model=n//2,
        scope="Initialization, saved weights, path ledger, clipped gradient, one fresh Adam update",
        reference={p:sha(source/p) for p in ("models.py", "fast.py", "fit.py", "study.py", "legacy.py")},
        delivery={p:sha(ROOT/"els"/p) for p in ("models.py", "fast.py", "training.py", "legacy.py")},
        results=results))


if __name__ == "__main__":
    main()
