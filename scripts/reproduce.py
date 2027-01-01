"""8개 대표 상품 대조. 전량 신규 계산, 기존 주문 재생, 저장 원장 검산은 구분합니다.

--sample original 은 기존 1,000경로, repeat 은 추가 1,000경로입니다.
both 는 두 번의 독립 결산을 차례대로 수행합니다. 추가 회차 결과는 출력 폴더 아래
repeat 폴더에 기록해 같은 번호의 기존 경로나 주문과 섞이지 않게 합니다.

verified  저장된 앞부분 + 검증 당시 복원한 뒷부분으로 할인 원장을 독립 결산
grouped   각 16경로 묶음의 원래 Q와 C로 미저장 주문을 직접 재탐색
parents   5시드·무헤지·앵커·앙상블을 동결 가중치로 다시 계산
resume    이전 묶음별 저장 주문까지 재생, 저장되지 않은 마지막 거래일들은 M=8192로 재탐색
replay    위에서 완성한 주문 기록으로 처음부터 만기까지 헤지 계정만 다시 계산
full      배포 주문 없이 A와 B를 새로 계산합니다. 중단 후에는 같은 명령에 --resume을 붙입니다.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock, Timeout
from els import reference as ref, fast, engine
from els.correction import WeightedPolicy
from els.journal import OrderJournal
from els.stable48 import Parent
from els.metrics import atomic, save_json, read, sha
from scripts.reference_blocks import full_ledger

VAL = ref.ROOT/"validation"


def checkbook(i,arm,book,sample="original"):
    before=ref.ledger(i,arm,sample)
    meta=read(ref.sample_root(sample)/"ledger"/f"{i}_{arm}_final.json")
    scores=ref.summary(book,meta["gamma"])
    # 각 지표의 최대 오차와 1,000개 경로 전체의 최대 오차를 분리합니다.
    errors={k:abs(scores[k]-v) for k,v in meta["metrics"].items()}
    diffs={k:float(np.max(np.abs(v.astype(float)-book[k].astype(float)))) for k,v in before.items()
           if k not in ("saturation_count","active_count")}
    exact=all(np.array_equal(book[k],before[k]) for k in ("redemption_day","event_code","ki_hit","path_id"))
    valid=(exact and max(diffs[k] for k in ("redemption_worst","payout"))<1e-9
           and diffs["discounted_pnl"]<1e-3 and diffs["discounted_fees"]<1e-4
           and diffs["max_holding"]<1e-3 and max(errors[k] for k in ("mse","he_cvar99","joint"))<1e-4)
    # 허용 오차를 넘은 경로와 묶음은 장치별 재검증을 위해 남긴다.
    bad = np.zeros(len(book["path_id"]), dtype=bool)
    for key,limit in (("discounted_pnl",1e-3),("discounted_fees",1e-4),("max_holding",1e-3),
                      ("redemption_worst",1e-9),("payout",1e-9)):
        bad |= np.abs(book[key]-before[key]) >= limit
    for key in ("redemption_day","event_code","ki_hit","path_id"):
        bad |= book[key] != before[key]
    return dict(passed=valid,events_equal=exact,scores=scores,metric_error=errors,max_error=diffs,
                sample=sample,failed_path_ids=np.flatnonzero(bad).tolist(),
                failed_blocks=np.unique(np.flatnonzero(bad)//16).tolist())


def targets(i, c, extend, sample="original"):
    """각 묶음 내에서 생존한 순서대로 저장된 주문을 경로 번호에 맞춰 정렬합니다."""
    n=1000
    table=np.full((c.T,n,3),np.nan)
    day=np.arange(c.T)
    end=ref.ledger(i,'ens',sample)['redemption_day']
    needed=(day[:,None]<end[None,:]) & np.asarray(c.hedge_days[:c.T])[:,None]
    if extend:
        with np.load(ref.sample_root(sample)/'ledger'/f'{i}_orders.npz',allow_pickle=False) as z:
            blocks,orders=z["blocks"],z["orders"]
        if blocks.shape!=(63,5) or not np.issubdtype(blocks.dtype,np.integer):
            raise ValueError("주문 묶음 형식 오류")
        if orders.shape!=(len(orders),3) or not np.isfinite(orders).all() or np.any(np.abs(orders)>48):
            raise ValueError("저장 주문 형식 또는 보유량 오류")
        offset=0
        for b,(done,steps,q,chunk,stop) in enumerate(blocks):
            sl=slice(16*b,min(n,16*b+16))
            mask=needed[:,sl].copy()
            rows=np.where(mask.any(1))[0]
            if len(rows)!=steps or not 0<=done<=steps or min(q,chunk)<1:
                raise ValueError("거래 달력 또는 주문 묶음이 원장과 다릅니다.")
            mask[rows[done:]]=False
            if not offset<=stop<=len(orders) or stop-offset!=int(mask.sum()):
                raise ValueError("주문 묶음의 경로 수 불일치")
            table[:,sl][mask]=orders[offset:stop]
            offset=stop
        if offset!=len(orders): raise ValueError("주문 수 오류")
    return table,needed


@torch.no_grad()
def run_weighted(i,device,mode,q,chunk,folder,sample="original",export_suffix=None,*,resume=None):
    m,c,net,premium,u,gate=ref.load(i,device)
    ledger_dir=ref.sample_root(sample)/"ledger"
    meta=read(ledger_dir/f"{i}_weighted_final.json")
    if (meta["seed"],meta["phase"],meta["inner"],meta["gate_inner"],meta["u"],meta["gate_u"])!=(
            42,"simulation",8192,8192,u,gate):
        raise ValueError("교정 난수와 부모 임계값을 확인하세요.")
    def make_policy(query,width):
        return WeightedPolicy(m,c,Parent(m,c,net),u=u,gate_u=gate,inner_paths=8192,
                              query_batch=int(query),scenario_chunk=int(width),
                              phase=meta["phase"],seed=meta["seed"])
    z=torch.from_numpy(ref.shocks(sample)).to(device)
    if mode=="full":
        # 전량 재탐색은 Q·C만 가져옵니다. 저장 주문과 기존 상환일은 읽지 않습니다.
        # 원래 계산처럼 묶음 간 발행일 주문 캐시를 공유하지 않습니다.
        with np.load(ledger_dir/f"{i}_orders.npz",allow_pickle=False) as rec:
            groups=rec["blocks"]
        if (groups.shape!=(63,5) or not np.issubdtype(groups.dtype,np.integer)
                or np.any(groups[:,2:4]<1)):
            raise ValueError("원래 계산의 내부 경로 묶음이 올바르지 않습니다.")
        def compute(query,width,shocks,directory,key):
            inner=make_policy(query,width)
            # CLI는 새 계산과 재개 모두 주문을 기록합니다. 기존 Python 직접 호출은 그대로 둡니다.
            journal=OrderJournal(inner,directory,key) if resume is not None else None
            row=engine.rollout(m,c,journal or inner,shocks,premium=premium)
            fresh=int(inner.gate_counts["decisions"])
            if journal is not None:
                journal.finish()
            return row, journal.decisions if journal is not None else fresh, fresh

        book,counts=full_ledger(folder,sample,i,z,groups,premium,meta,compute,resume=resume)
        result=checkbook(i,"weighted",book,sample)
        result.update(mode=mode,device=str(device),inner=8192,**counts)
        return result
    inner=make_policy(q,chunk)
    table,mask=targets(i,c,mode in ("resume","grouped","verified"),sample)
    needed=mask & np.isnan(table[:,:,0])
    if mode=="grouped":
        with np.load(ledger_dir/f"{i}_orders.npz",allow_pickle=False) as source:
            blocks=source["blocks"]
    if mode=="verified":
        # 단 하나의 관측치도 과거의 PnL을 대입하지 않습니다. 복원한 주문만 이용합니다.
        with np.load(ledger_dir/f"{i}_suffix.npz",allow_pickle=False) as recorded:
            if (not np.array_equal(np.argwhere(needed),recorded["index"]) or
                    recorded["orders"].shape!=(int(needed.sum()),3)):
                raise ValueError("주문 좌표와 약정 일정 불일치")
            table[needed]=recorded["orders"]
        if not np.isfinite(table[mask]).all() or np.max(np.abs(table[mask]))>48:
            raise ValueError("복원한 주문이 올바르지 않습니다.")
    trace=folder/f"{i}_completed_orders.npy"
    if mode in ("grouped","group_replay"):trace=folder/f"{i}_group_orders.npy"
    if mode in ('replay','group_replay'):
        saved=np.load(trace,allow_pickle=False)
        if saved.shape!=(int(mask.sum()),3) or not np.isfinite(saved).all() or np.any(np.abs(saved)>48):
            raise ValueError("재생 주문의 수량이나 회차가 일치하지 않습니다.")
        table[mask]=saved
    # 재생시 ID는 주문 행을 찾는 데만 쓰며 시나리오 생성 및 후보 점수에 전달하지 않습니다.
    live_id=np.arange(1000)
    expected_days=ref.ledger(i,'ens',sample)['redemption_day']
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
    data=engine.rollout(m,c,Policy(),z,premium=premium)
    book={k:v.cpu().numpy() for k,v in data.items()}
    book['path_id']=live_id
    result=checkbook(i,"weighted",book,sample)
    if mode in ("resume","grouped"):
        atomic(trace,lambda f: np.save(f,table[mask],allow_pickle=False))
    if export_suffix is not None:
        if mode!="grouped" or generated!=int(needed.sum()) or not np.isfinite(table[needed]).all():
            raise ValueError("미저장 주문 복원 수 불일치")
        # 재계산 기록은 입력 디렉터리와 분리한다. 대조 실패도 결과 JSON에 남긴다.
        item=export_suffix/f"{i}_suffix.npz"
        atomic(item,lambda f:np.savez_compressed(f,index=np.argwhere(needed),orders=table[needed]))
        result["suffix_sha256"]=sha(item)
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
    ap.add_argument('--sample',choices=['original','repeat','both'],default='original',
                    help='기존 original, 신규 repeat, 두 회차 각각 both')
    ap.add_argument('--resume',action='store_true',
                    help='full 전용. 같은 출력 폴더의 완료 묶음과 미완료 묶음의 확정 주문에서 이어갑니다.')
    ap.add_argument('--export-suffix',type=Path,
                    help='grouped 한 회차에서 재계산한 미저장 주문을 지정 폴더에 내보냅니다.')
    args=ap.parse_args()
    samples=("original","repeat") if args.sample=="both" else (args.sample,)
    jobs=[(s,args.output if s=="original" else args.output/"repeat") for s in samples]
    if args.resume:
        if args.mode!="full":
            ap.error("--resume은 full 전용입니다. resume 모드는 배포 주문의 누락 구간을 복원합니다.")
        if not any((folder/"full_blocks"/i/"state.json").is_file() for _,folder in jobs for i in args.issue):
            ap.error("선택한 상품과 회차의 full 저장 기록이 없습니다. --output 경로를 확인하세요.")
    if args.export_suffix is not None:
        if args.mode!='grouped' or args.sample=='both':
            ap.error('--export-suffix는 grouped 한 회차에만 사용하세요.')
        if args.export_suffix.resolve().is_relative_to(ref.REF.resolve()):
            ap.error('기준 원장 외부의 출력 폴더를 지정하세요.')
    if min(args.threads,args.q,args.chunk)<1:
        ap.error('threads, q, chunk는 모두 양수여야 합니다.')
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    failed=[]
    for sample,folder in jobs:
        folder.mkdir(parents=True,exist_ok=True)
        if args.mode=="full":
            try:
                # 상품별 묶음과 함께 회차별 full.json도 한 프로세스만 갱신합니다.
                with FileLock(str(folder/"full.lock"),timeout=0):
                    failed.extend(evaluate(args,folder,sample))
            except Timeout:
                ap.error(f"{folder}에서 이미 full 계산이 실행 중입니다.")
            except KeyboardInterrupt:
                ap.exit(130,"교정 중단. 같은 명령 끝에 --resume을 붙여 이어가세요.\n")
        else:
            failed.extend(evaluate(args,folder,sample))
    if failed:raise ValueError("불일치 "+str(failed))


def evaluate(args,folder,sample):
    val=folder/f"{args.mode}.json"
    status=read(val) if val.exists() and len(args.issue)<8 else {}
    failed=[]
    for i in args.issue:
        for arm in (('ens','none','a48','r42','r43','r44','r45','r46') if args.mode=='parents' else ['weighted']):
            key=f'{i}_{arm}'
            start=time.perf_counter()
            if arm!='weighted':
                m,c,net,premium,*_=ref.load(i,args.device,arm)
                values=fast.evaluate_batch(m,c,net,torch.from_numpy(ref.shocks(sample)).to(m.device),premium)
                book={k:v.cpu().numpy() for k,v in values.items()}
                book["path_id"]=np.arange(1000)
                result=checkbook(i,arm,book,sample)
                result.update(device=args.device,mode=args.mode)
            else:
                options={"resume":args.resume} if args.mode=="full" else {}
                result=run_weighted(i,args.device,args.mode,args.q,args.chunk,folder,sample,args.export_suffix,**options)
            result["seconds"]=time.perf_counter()-start
            status[key]=result
            if not result['passed']:failed.append((sample,key))
            print(sample,key,result["passed"],round(result["seconds"],2),result["max_error"]["discounted_pnl"],
                  result["metric_error"]["mse"],flush=True)
            save_json(val,status)
    return failed


if __name__=='__main__':main()
