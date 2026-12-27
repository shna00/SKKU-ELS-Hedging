"""연구 원본을 읽을 수 있는 환경 전용. 저장되지 않은 거래 전부에서 주문 계산을 두 번 수행합니다.

미래 상환일과 기존 수익은 교정기에 전혀 전달되지 않습니다. 원본으로 계산한 현재 주문과
이관본 주문이 같은 입력에서 얼마나 다른지 측정합니다. 파일 쓰기는 검증 폴더에만 합니다.
"""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch

from els import reference as ref, engine as new_engine, correction as port, stable48
from els.metrics import save_json, read
from scripts.reproduce import targets, checkbook, VAL


@torch.no_grad()
def compare(i, src, device):
    old_m, old_c, old_p, state = src._source(i, device)
    m,c,net,price,u,gate = ref.load(i, device)
    opts = dict(u=u,gate_u=gate,inner_paths=8192,phase="simulation",seed=42)
    old=src.correction.WeightedPolicy(old_m,old_c,old_p,**opts)
    new=port.WeightedPolicy(m,c,stable48.Parent(m,c,net),**opts)
    table, mask=targets(i,c,True)
    with np.load(ref.REF/"ledger"/f"{i}_orders.npz") as data:
        blocks = data["blocks"]
    n=changed=0
    max_error=0.
    active=np.arange(1000)
    # 쿼리 군집과 내부 난수 분할은 원래 사용했던 묶음을 그대로 따릅니다.
    class Compare:
        def act(self,day,spot,hit,elig,h,sleeves,*,cash):
            nonlocal active,n,max_error,changed
            active=np.flatnonzero(mask[day])
            if len(active)!=len(spot):
                raise ValueError("경로 수 불일치")
            missing=np.flatnonzero(~np.isfinite(table[day,active,0]))
            for b in np.unique(active[missing]//16):
                rows=missing[active[missing]//16==b]
                ix=torch.as_tensor(rows, device=spot.device)
                for obj in (old,new):
                    obj.query_batch,obj.scenario_chunk=map(int,blocks[b,2:4])
                y0,y1=[obj.act(day,spot[ix],hit[ix],elig[ix],h[ix],cash=cash[ix])[0]
                       for obj in (old,new)]
                changed+=sum(a!=b for a,b in zip(old.last_diagnostic["labels"],new.last_diagnostic["labels"]))
                max_error=max(max_error,float((y0-y1).abs().max()))
                table[day,active[rows]]=y1.cpu().numpy()
                n+=len(rows)
            return spot.new_tensor(table[day,active]),None
    z=torch.from_numpy(ref.shocks()).to(m.device)
    book=new_engine.rollout(m,c,Compare(),z,premium=price)
    data={k:v.cpu().numpy() for k,v in book.items()}
    data["path_id"]=np.arange(1000)
    saved=ref.ledger(i,"weighted")
    delta=np.abs(data["discounted_pnl"]-saved["discounted_pnl"])
    return dict(passed=bool(max_error<1e-10 and not changed),orders=n,action_error=max_error,
                label_changes=changed,archived_max_path=int(delta.argmax()),
                archived_pnl_ge_1e3=int((delta>=.001).sum()),archived=checkbook(i,'weighted',data))


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--source",type=Path,default=Path("../els8_ensemble_20261224"))
    args.add_argument("--device",default="cuda:0")
    args.add_argument("--issue",nargs="+",choices=ref.ISSUES,default=ref.ISSUES)
    opt=args.parse_args()
    sys.path.insert(0,str(opt.source.resolve()))
    import stageworker
    path=VAL/"tail_parity.json"
    audit=read(path) if path.exists() and len(opt.issue)<8 else {}
    for i in opt.issue:
        start=time.perf_counter()
        audit[i]=compare(i,stageworker,opt.device)
        print(i,audit[i]['orders'],audit[i]['action_error'],audit[i]['label_changes'],
              audit[i]['archived_max_path'],int(time.perf_counter()-start),flush=True)
        save_json(path,audit)
    if not all(row['passed'] for row in audit.values()):
        raise ValueError("양쪽 구현에서 서로 다른 주문이 발생했습니다.")


if __name__=="__main__":
    main()
