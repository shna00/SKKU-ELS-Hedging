"""새 계약용 실행 함수. 기준 8개 원장에 의존하지 않는 독립된 경로입니다."""
from pathlib import Path

import numpy as np
import torch

from . import training, engine, pricing, config, reference
from .metrics import read, save_json, atomic, sha
from .stable48 import Parent
from .correction import WeightedPolicy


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


@torch.no_grad()
def simulate(bundle, *, paths=1000, outer_batch=16, strategies=("none","ens","weighted"),
             inner_paths=8192, query_batch=2, scenario_chunk=2048, seed=42, stream="test",
             output=None, progress=None):
    """각 묶음의 같은 시장경로로 전략들을 비교합니다. 두 내부 난수열은 외부와 다릅니다.

    output을 주면 묶음마다 결과를 저장합니다. 동일 설정으로 호출하면 이미
    끝난 묶음을 검사하고 건너뜁니다. 마지막에 전체 손실을 합쳐 CVaR를 구합니다.
    """
    import hashlib
    m,c,net,premium,u,gate = bundle
    if m.as_of_day or not stream or not strategies or len(set(strategies))!=len(strategies):
        raise ValueError("발행일의 시장과 고유한 전략 목록, 시험 난수 이름이 필요합니다.")
    if not set(strategies) <= {"none","ens","weighted"}:
        raise ValueError("지원하는 전략은 none, ens, weighted입니다.")
    training._paths(paths)
    training._paths(outer_batch)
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
        manifest=folder/"simulation.json"
        if manifest.exists():
            if read(manifest)!=identity:
                raise ValueError("시험 조건이 다릅니다. 새 결과 폴더를 지정하세요.")
        elif folder.exists() and any(folder.iterdir()):
            raise ValueError("빈 결과 폴더가 필요합니다.")
        else:
            save_json(manifest,identity)
    parts = {s: [] for s in strategies}
    # 난수는 외부 경로 번호와 짝 번호로 결정합니다. 묶음 크기는 경로를 바꾸지 않습니다.
    for start in range(0,paths,outer_batch):
        n = min(outer_batch,paths-start)
        z = torch.from_numpy(np.concatenate([training.shocks(m,2,"transfer-outer",stream,k,seed=seed)
                                            for k in range(start,start+n,2)])).to(m.device)
        for arm in strategies:
            if folder is not None:
                name=folder/"blocks"/f"{arm}_{start:07d}.npz"
                meta=name.with_suffix(".json")
                if meta.exists():
                    if read(meta)["sha256"]!=sha(name):
                        raise ValueError("결과 묶음이 변경되었습니다.")
                    with np.load(name,allow_pickle=False) as data:
                        parts[arm].append(dict(data))
                    continue
            out = engine.rollout(m,c,policies[arm],z,premium=premium)
            data = {k:v.cpu().numpy() for k,v in out.items()}
            data["path_id"] = np.arange(start,start+n)
            if folder is not None:
                atomic(name,lambda f:np.savez_compressed(f,**data))
                save_json(meta,dict(sha256=sha(name)))
            parts[arm].append(data)
        if progress is not None:
            progress(start+n,paths)
    books = {s:{k:np.concatenate([p[k] for p in rows]) for k in rows[0]} for s,rows in parts.items()}
    for ledger in books.values():
        for key in ("path_id","ki_hit","redemption_day","event_code","payout","redemption_worst"):
            if not np.allclose(ledger[key],books[strategies[0]][key],atol=1e-10,rtol=1e-12):
                raise ValueError("같은 시장에서 약정 사건이 달라졌습니다.")
    if folder is not None:
        gamma=1./float(m.discount[c.T])
        save_json(folder/"metrics.json",{k:reference.summary(v,gamma,m.lam) for k,v in books.items()})
        from .report import make
        make(books,folder,gamma=gamma,lam=m.lam,title=c.issue)
    return books

