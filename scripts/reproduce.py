"""8개 대표 상품 대조. 전량 신규 계산, 기존 주문 재생, 저장 원장 검산은 구분합니다.

verified  저장된 앞부분 + 검증 당시 복원한 뒷부분으로 할인 원장을 독립 결산
grouped   각 16경로 묶음의 원래 Q와 C로 미저장 주문을 직접 재탐색
parents   5시드·무헤지·앵커·앙상블을 동결 가중치로 다시 계산
resume    이전 묶음별 저장 주문까지 재생, 저장되지 않은 마지막 거래일들은 M=8192로 재탐색
replay    위에서 완성한 주문 기록으로 처음부터 만기까지 헤지 계정만 다시 계산
full      기존 주문을 전혀 사용하지 않고 모든 거래일에 A와 B를 새로 계산 (매우 긴 작업)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from els import reference as ref, fast, engine
from els.correction import WeightedPolicy
from els.stable48 import Parent
from els.metrics import save_json, read

VAL = ref.ROOT/"validation"


def checkbook(i,arm,book):
    before=ref.ledger(i,arm)
    meta=read(ref.REF/"ledger"/f"{i}_{arm}_final.json")
    scores=ref.summary(book,meta["gamma"])
    # 각 지표의 최대 오차와 1,000개 경로 전체의 최대 오차를 분리합니다.
    errors={k:abs(scores[k]-v) for k,v in meta["metrics"].items()}
    diffs={k:float(np.max(np.abs(v.astype(float)-book[k].astype(float)))) for k,v in before.items()
           if k not in ("saturation_count","active_count")}
    exact=all(np.array_equal(book[k],before[k]) for k in ("redemption_day","event_code","ki_hit","path_id"))
    valid=(exact and max(diffs[k] for k in ("redemption_worst","payout"))<1e-9
           and diffs["discounted_pnl"]<1e-3 and diffs["discounted_fees"]<1e-4
           and diffs["max_holding"]<1e-3 and max(errors[k] for k in ("mse","he_cvar99","joint"))<1e-4)
    return dict(passed=valid,events_equal=exact,scores=scores,metric_error=errors,max_error=diffs)


def targets(i, c, extend):
    """각 묶음 내에서 생존한 순서대로 저장된 주문을 경로 번호에 맞춰 정렬합니다."""
    n=1000
    table=np.full((c.T,n,3),np.nan)
    day=np.arange(c.T)
    end=ref.ledger(i,'ens')['redemption_day']
    needed=(day[:,None]<end[None,:]) & np.asarray(c.hedge_days[:c.T])[:,None]
    if extend:
        z=np.load(ref.REF/'ledger'/f'{i}_orders.npz')
        offset=0
        for b,(done,steps,q,chunk,stop) in enumerate(z["blocks"]):
            sl=slice(16*b,min(n,16*b+16))
            mask=needed[:,sl].copy()
            rows=np.where(mask.any(1))[0]
            if len(rows)!=steps: raise ValueError("거래 달력이 원장과 다릅니다.")
            mask[rows[done:]]=False
            table[:,sl][mask]=z["orders"][offset:stop]
            offset=stop
        if offset!=len(z['orders']): raise ValueError("주문 수 오류")
    return table,needed


@torch.no_grad()
def run_weighted(i,device,mode,q,chunk,folder):
    m,c,net,premium,u,gate=ref.load(i,device)
    inner=WeightedPolicy(m,c,Parent(m,c,net),u=u,gate_u=gate,inner_paths=8192,
                         query_batch=q,scenario_chunk=chunk)
    z=torch.from_numpy(ref.shocks()).to(device)
    table,mask=targets(i,c,mode in ("resume","grouped","verified"))
    if mode=="grouped":
        with np.load(ref.REF/"ledger"/f"{i}_orders.npz") as source:
            blocks=source["blocks"]
    if mode=="verified":
        # 단 하나의 관측치도 과거의 PnL을 대입하지 않습니다. 복원한 주문만 이용합니다.
        needed=mask & np.isnan(table[:,:,0])
        with np.load(ref.REF/"ledger"/f"{i}_suffix.npz",allow_pickle=False) as recorded:
            if not np.array_equal(np.argwhere(needed),recorded["index"]):
                raise ValueError("주문 좌표와 약정 일정 불일치")
            table[needed]=recorded["orders"]
        if not np.isfinite(table[mask]).all() or np.max(np.abs(table[mask]))>48:
            raise ValueError("복원한 주문이 올바르지 않습니다.")
    trace=folder/f"{i}_completed_orders.npy"
    if mode in ("grouped","group_replay"):trace=folder/f"{i}_group_orders.npy"
    if mode in ('replay','group_replay'):
        table[mask]=np.load(trace,allow_pickle=False)
    # 재생시 ID는 주문 행을 찾는 데만 쓰며 시나리오 생성 및 후보 점수에 전달하지 않습니다.
    live_id=np.arange(1000)
    expected_days=ref.ledger(i,'ens')['redemption_day']
    generated=0
    class Policy:
        def act(self,day,spot,hit,elig,h,sleeves=None,*,cash):
            nonlocal generated
            ids=live_id[expected_days>day]
            if len(ids)!=len(spot) or not mask[day,ids].all(): raise ValueError("상환 상태 불일치")
            rows=table[day,ids]
            missing=np.flatnonzero(~np.isfinite(rows[:,0]))
            if len(missing):
                if mode in ('replay','group_replay','verified'):raise ValueError("주문 누락")
                groups=(np.unique(ids[missing]//16) if mode=="grouped" else [None])
                for b in groups:
                    rows=missing if b is None else missing[ids[missing]//16==b]
                    ix=torch.as_tensor(rows,device=spot.device)
                    if b is None:
                        inner.query_batch=min(q,max(1,3200//max(c.T-day,1)))
                    else:
                        inner.query_batch,inner.scenario_chunk=map(int,blocks[b,2:4])
                    target,_=inner.act(day,spot[ix],hit[ix],elig[ix],h[ix],cash=cash[ix])
                    table[day,ids[rows]]=target.cpu().numpy()
                    generated+=len(ix)
            return torch.as_tensor(table[day,ids],device=spot.device),None
    # 전체 재탐색은 조건부 상태에서 사용 가능한 정보만 사용하며, 과거 주문을 참조하지 않습니다.
    if mode=="full":
        with np.load(ref.REF/"ledger"/f"{i}_orders.npz") as rec:
            groups=rec["blocks"]
        chunks=[]
        for b,(_,_,query,width,_) in enumerate(groups):
            inner.query_batch,inner.scenario_chunk=int(query),int(width)
            chunks.append(engine.rollout(m,c,inner,z[16*b:16*(b+1)],premium=premium))
        data={key:torch.cat([row[key] for row in chunks]) for key in chunks[0]}
        generated=int(inner.gate_counts['decisions'])
    else:
        data=engine.rollout(m,c,Policy(),z,premium=premium)
    book={k:v.cpu().numpy() for k,v in data.items()}
    book['path_id']=live_id
    result=checkbook(i,"weighted",book)
    if mode in ("resume","grouped"):
        np.save(trace,table[mask],allow_pickle=False)
    result.update(mode=mode,actions=int(mask.sum()),regenerated=generated,device=str(device),inner=8192)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['parents','resume','replay','full','grouped','group_replay','verified'])
    ap.add_argument('--issue',nargs='+',default=ref.ISSUES,choices=ref.ISSUES)
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--q',type=int,default=12)
    ap.add_argument('--chunk',type=int,default=4096)
    ap.add_argument('--threads',type=int,default=3)
    ap.add_argument('--output',type=Path,default=ref.ROOT/'results'/'verification')
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    val=args.output/f"{args.mode}.json"
    status=read(val) if val.exists() and len(args.issue)<8 else {}
    failed=[]
    for i in args.issue:
        for arm in (('ens','none','a48','r42','r43','r44','r45','r46') if args.mode=='parents' else ['weighted']):
            key=f'{i}_{arm}'
            start=time.perf_counter()
            if arm!='weighted':
                m,c,net,premium,*_=ref.load(i,args.device,arm)
                values=fast.evaluate_batch(m,c,net,torch.from_numpy(ref.shocks()).to(m.device),premium)
                book={k:v.cpu().numpy() for k,v in values.items()}
                book["path_id"]=np.arange(1000)
                result=checkbook(i,arm,book)
                result.update(device=args.device,mode=args.mode)
            else:
                result=run_weighted(i,args.device,args.mode,args.q,args.chunk,args.output)
            result["seconds"]=time.perf_counter()-start
            status[key]=result
            if not result['passed']:failed.append(key)
            print(key,result["passed"],round(result["seconds"],2),result["max_error"]["discounted_pnl"],
                  result["metric_error"]["mse"],flush=True)
            save_json(val,status)
    if failed:raise ValueError("불일치 "+str(failed))
if __name__=='__main__':main()
