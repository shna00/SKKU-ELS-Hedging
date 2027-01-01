"""새 계약용 실행 함수. 기준 8개 원장에 의존하지 않는 독립된 경로입니다."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import training, engine, pricing, config, reference
from .metrics import read, save_json, atomic, sha
from .stable48 import Parent
from .correction import WeightedPolicy
from .journal import OrderJournal


def train(spec, output, *, device="cpu", price_options=None, fit_options=None, callback=None):
    """발행일 자본은 한 번만 계산하여 모든 학습·검증·평가에 공통 적용합니다."""
    m, c = config.load(spec, device)
    out = Path(output)
    quote = out/"issuance_price.json"
    options = price_options or {}
    if quote.exists():
        previous = read(quote)
        if previous["market_id"] != training._market_id(m, c):
            raise ValueError("다른 발행조건의 모형입니다.")
        info = previous["price"]
        if options and pricing.price(m,c,**options) != info:
            raise ValueError("발행가 산정이 바뀌면 별도 출력 폴더가 필요합니다.")
    else:
        info = pricing.price(m, c, **options)
    net, u, gate = training.fit(m,c,info["premium"],out,callback=callback,**(fit_options or {}))
    if not quote.exists():
        save_json(quote, dict(market_id=training._market_id(m,c), price=info))
    return m,c,net,info["premium"],u,gate


def trained(spec, output, device="cpu"):
    m,c = config.load(spec, device)
    net,u,gate = training.load(m,c,output)
    return m,c,net,read(Path(output)/"training.json")["premium"],u,gate


def outer_shocks(market, start, n, stream, seed):
    """기존 일괄 실행과 같은 순서로 외부 충격을 생성한다. 묶음 경계는 항상 짝수다."""
    return np.concatenate([training.shocks(market, 2, "transfer-outer", stream, k, seed=seed)
                           for k in range(start, start+n, 2)])


def load_block(name, start, n, *, manifest_hash=None):
    meta = read(name.with_suffix(".json"))
    if manifest_hash is not None and (meta.get("manifest") != manifest_hash
                                      or meta.get("block") != name.stem):
        raise ValueError(f"다른 평가 조건 또는 전략의 묶음입니다. {name}")
    if meta["sha256"] != sha(name):
        raise ValueError(f"결과 묶음이 변경되었습니다. {name}")
    with np.load(name, allow_pickle=False) as data:
        part = dict(data)
    if not np.array_equal(part["path_id"], np.arange(start, start+n)):
        raise ValueError(f"경로 번호가 다릅니다. {name}")
    return part


@torch.no_grad()
def simulate(bundle, *, paths=1000, outer_batch=16, strategies=("none","ens","weighted"),
             inner_paths=8192, query_batch=2, scenario_chunk=2048, seed=42, stream="test",
             output=None, progress=None, bank=None, publish=True, journal=False,
             partition=None):
    """각 묶음의 같은 시장경로로 전략들을 비교합니다. 두 내부 난수열은 외부와 다릅니다.

    output을 주면 묶음마다 결과를 저장합니다. 동일 설정으로 호출하면 이미
    끝난 묶음을 검사하고 건너뜁니다. 마지막에 전체 손실을 합쳐 CVaR를 구합니다.
    """
    m,c,net,premium,u,gate = bundle
    if m.as_of_day or not stream or not strategies or len(set(strategies))!=len(strategies):
        raise ValueError("발행일의 시장과 고유한 전략 목록, 시험 난수 이름이 필요합니다.")
    if not set(strategies) <= {"none","ens","weighted"}:
        raise ValueError("지원하는 전략은 none, ens, weighted입니다.")
    training._paths(paths)
    training._paths(outer_batch)
    if bank is not None and (bank.shape != (paths, m.steps, m.dim) or bank.dtype != np.float64):
        raise ValueError("저장한 평가 충격의 경로 수·기간·자산 수를 확인하세요.")
    if (partition is not None or journal) and output is None:
        raise ValueError("분할·재개 평가에는 저장 폴더가 필요합니다.")
    if partition is not None and (not 0 <= partition[0] < partition[1] or publish):
        raise ValueError("분할 작업 번호를 확인하세요. 집계는 모든 작업이 완료된 뒤 진행합니다.")
    ensemble = Parent(m,c,net)
    policies = dict(none=None, ens=ensemble)
    if "weighted" in strategies:
        policies["weighted"] = WeightedPolicy(m,c,ensemble,u=u,gate_u=gate,inner_paths=inner_paths,
                               query_batch=query_batch,scenario_chunk=scenario_chunk,seed=seed)
    folder = Path(output) if output is not None else None
    if folder is not None:
        digest=hashlib.sha256()
        for name,x in net.state_dict().items():
            digest.update(name.encode())
            digest.update(x.detach().cpu().contiguous().numpy().tobytes())
        identity=dict(version="transfer-1",market=training._market_id(m,c),model=digest.hexdigest(),
                      premium=premium,u=u,gate=gate,seed=seed,stream=stream,paths=paths,
                      outer_batch=outer_batch,inner_paths=inner_paths,q=query_batch,
                      chunk=scenario_chunk,strategies=list(strategies))
        if bank is not None:
            identity["bank_sha256"] = hashlib.sha256(memoryview(bank).cast("B")).hexdigest()
        manifest=folder/"simulation.json"
        if manifest.exists():
            if read(manifest)!=identity:
                raise ValueError("시험 조건이 다릅니다. 새 결과 폴더를 지정하세요.")
        elif folder.exists() and any(folder.iterdir()):
            raise ValueError("빈 결과 폴더가 필요합니다.")
        else:
            save_json(manifest,identity)
        # 단계별 실행에서는 파일 쌍을 통째로 잘못 복사해도 다른 조건·전략을 감지한다.
        manifest_hash = sha(manifest) if bank is not None else None
    parts = {s: [] for s in strategies}
    # 난수는 외부 경로 번호와 짝 번호로 결정합니다. 묶음 크기는 경로를 바꾸지 않습니다.
    for block, start in enumerate(range(0,paths,outer_batch)):
        if partition is not None and block % partition[1] != partition[0]:
            continue
        n = min(outer_batch,paths-start)
        values = (outer_shocks(m, start, n, stream, seed) if bank is None else bank[start:start+n])
        z = torch.from_numpy(values).to(m.device)
        for arm in strategies:
            if folder is not None:
                name=folder/"blocks"/f"{arm}_{start:07d}.npz"
                meta=name.with_suffix(".json")
                if meta.exists():
                    parts[arm].append(load_block(name, start, n, manifest_hash=manifest_hash))
                    continue
            policy = policies[arm]
            if journal and arm == "weighted":
                policy = OrderJournal(policy, folder/"orders"/f"{start:07d}",
                                      f"{sha(manifest)}/{start}")
            out = engine.rollout(m,c,policy,z,premium=premium)
            if isinstance(policy, OrderJournal):
                policy.finish()
            data = {k:v.cpu().numpy() for k,v in out.items()}
            data["path_id"] = np.arange(start,start+n)
            if folder is not None:
                atomic(name,lambda f:np.savez_compressed(f,**data))
                stamp = dict(sha256=sha(name))
                if manifest_hash is not None:
                    stamp.update(manifest=manifest_hash, block=name.stem)
                save_json(meta, stamp)
            parts[arm].append(data)
        if progress is not None:
            progress(start+n,paths)
    if partition is not None:
        return None
    books = {s:{k:np.concatenate([p[k] for p in rows]) for k in rows[0]} for s,rows in parts.items()}
    for ledger in books.values():
        for key in ("path_id","ki_hit","redemption_day","event_code","payout","redemption_worst"):
            if not np.allclose(ledger[key],books[strategies[0]][key],atol=1e-10,rtol=1e-12):
                raise ValueError("같은 시장에서 약정 사건이 달라졌습니다.")
    if folder is not None and publish:
        gamma=1./float(m.discount[c.T])
        save_json(folder/"metrics.json",{k:reference.summary(v,gamma,m.lam) for k,v in books.items()})
        from .report import make
        make(books,folder,gamma=gamma,lam=m.lam,title=c.issue)
    return books

