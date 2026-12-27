"""대표 8개의 첫 거래일 주문을 발행 정보와 8,192개 내부 경로에서 새로 계산합니다."""
import argparse
from pathlib import Path
import sys

import torch
import numpy as np
from els import reference as ref, stable48, correction
from els.metrics import save_json


@torch.no_grad()
def calculate(i,device,original=None):
    m,c,net,capital,u,gate=ref.load(i,device)
    qs=dict(inner_paths=8192,query_batch=1,scenario_chunk=4096,seed=42,phase="simulation",u=u,gate_u=gate)
    policy=correction.WeightedPolicy(m,c,stable48.Parent(m,c,net),**qs)
    x=m.sigma.new_full((1,m.dim),100.)
    def order(p):
        return p.act(0,x,torch.tensor([c.initial_hit],device=m.device),c.initial_eligibility(1),
                     torch.zeros_like(x),cash=x.new_tensor([capital]))[0].cpu().numpy()[0]
    y=order(policy)
    row=dict(decision=policy.last_diagnostic['labels'][0],holdings=y.tolist(),inner=8192)
    if original is not None:
        m0,c0,p0,st=original._source(i,device)
        baseline=original.correction.WeightedPolicy(m0,c0,p0,**qs)
        row["source_error"]=float(abs(order(baseline)-y).max())
        row["same_label"]=row["decision"]==baseline.last_diagnostic["labels"][0]
    # 이전 결과는 주문을 확정한 뒤에만 불러옵니다.
    with np.load(ref.REF/'ledger'/f'{i}_orders.npz',allow_pickle=False) as data:
        row["first_block_error"]=float(abs(y-data["orders"][0]).max())
    row["passed"]=row.get("source_error",0.)<1.e-10 and row.get("same_label",True) and row["first_block_error"]<1.e-3
    return row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',default="cuda:0")
    ap.add_argument('--source',type=Path)
    ap.add_argument('--output',type=Path,default=ref.ROOT/"results"/"issue_actions.json")
    opt=ap.parse_args()
    original=None
    if opt.source:
        sys.path.insert(0,str(opt.source.resolve()))
        import stageworker as original
    if opt.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(.24,torch.device(opt.device))
    result={}
    for i in ref.ISSUES:
        row=calculate(i,opt.device,original)
        print(i,row,flush=True)
        result[i]=row
        save_json(opt.output,result)
    if not all(r["passed"] for r in result.values()):
        raise ValueError("최초 주문을 확인하세요.")


if __name__=="__main__":
    main()
