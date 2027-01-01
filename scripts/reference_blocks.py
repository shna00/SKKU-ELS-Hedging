"""대표상품 전량 교정을 16경로 단위로 저장합니다. 원본 주문·손익은 재개에 사용하지 않습니다."""
from hashlib import sha256
import json
from time import monotonic

import numpy as np
import torch

from els import reference as ref
from els.metrics import atomic, read, save_json, sha


def full_ledger(folder, sample, issue, shocks, groups, premium, meta, compute, *, resume):
    """묶음 파일을 먼저 확정한 뒤 state.json을 교체합니다. 미확정 묶음만 다시 계산합니다."""
    root = folder / "full_blocks" / issue
    manifest = root / "state.json"
    # ref.load에서 이미 검증한 6개 가중치와 두 검증 표본의 지문이 thresholds에 들어 있습니다.
    # 재개 시에도 이전 상품·시장, 외부 충격 배열, 내부 난수와 Q/C가 일치해야 합니다.
    identity = dict(
        version="reference-full-v1", sample=sample, issue=issue, premium=premium,
        checkpoint=sha(ref.ROOT / "checkpoints" / issue / "thresholds.json"),
        market=sha(ref.REF / "issuance.json"),
        shocks=sha256(shocks.cpu().contiguous().numpy().tobytes()).hexdigest(),
        device=str(shocks.device), torch=str(torch.__version__), threads=torch.get_num_threads(),
        groups=groups[:, 2:4].tolist(), **{k: meta[k] for k in
            ("seed", "phase", "inner", "gate_inner", "u", "gate_u")})
    digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if manifest.exists():
        if not resume:
            raise FileExistsError(f"{root}에 계산 기록이 있습니다. --resume을 붙이거나 새 폴더를 지정하세요.")
        state = read(manifest)
        if state["identity"] != identity or len(state["blocks"]) > len(groups):
            raise ValueError(f"{root}의 저장 조건과 현재 계산 조건이 다릅니다.")
    else:
        if root.exists() and any(root.glob("*.npz")):
            raise ValueError(f"{manifest}가 누락되었습니다. 기존 기록을 보존하고 새 폴더를 사용하세요.")
        state = dict(identity=identity, blocks=[])
        save_json(manifest, state)

    blocks = state["blocks"]
    reused = len(blocks)
    chunks = []
    regenerated = 0
    tag = f"{sample} · {issue}회"
    for b, (q, width) in enumerate(groups[:, 2:4]):
        path = root / f"{b:03d}.npz"
        start, end = 16*b, min(16*(b+1), len(shocks))
        if b < reused:
            if not path.is_file() or sha(path) != blocks[b]["sha256"]:
                raise ValueError(f"묶음 파일 누락 또는 변경 · {path}")
            with np.load(path, allow_pickle=False) as data:
                row = dict(data)
        else:
            print(f"{tag} · {b+1}/{len(groups)} 계산 중 · 경로 {start+1}–{end}", flush=True)
            t = monotonic()
            tensors, actions, fresh = compute(q, width, shocks[start:end], root / f"orders_{b:03d}", f"{digest}-{b}")
            regenerated += fresh
            row = {k: v.cpu().numpy() for k, v in tensors.items()}
        if (not row or (chunks and row.keys() != chunks[0].keys())
                or any(v.shape != (end-start,) or not np.isfinite(v).all() for v in row.values())):
            raise ValueError(f"교정 결과의 경로 수, 항목 또는 유한값을 확인하세요. {path}")
        if b >= reused:
            atomic(path, lambda f: np.savez_compressed(f, **row))
            blocks.append(dict(sha256=sha(path), actions=actions, seconds=monotonic()-t))
            save_json(manifest, state)
            print(f"{tag} · {b+1}/{len(groups)} 저장 완료", flush=True)
        elif b+1 == reused:
            print(f"{tag} · 기존 {reused}/{len(groups)}개 묶음 검증 및 복원 완료", flush=True)
        chunks.append(row)

    book = {k: np.concatenate([part[k] for part in chunks]) for k in chunks[0]}
    book["path_id"] = np.arange(len(shocks))
    return book, dict(actions=sum(b["actions"] for b in blocks), regenerated=regenerated,
                      reused_blocks=reused, compute_seconds=sum(b["seconds"] for b in blocks))
