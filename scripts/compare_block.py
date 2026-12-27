"""원래 실행 장치에서 16개 외부 경로 묶음 하나를 대조합니다.

연구 원본의 runs/part와 결과·가중치를 읽을 수 있어야 합니다. 연구본에 쓰지 않습니다.
기존 거래는 순서대로 원장에 재생하고 저장되지 않은 뒷부분은 원본과 이관본에서
각각 다시 제안·검사합니다. 원본 기록에 따라 주문 수량을 조정하지 않습니다.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from els import engine, models, stable48, correction


@torch.no_grad()
def compare(source, i, block, device):
    source=Path(source).resolve()
    sys.path.insert(0,str(source))
    import stageworker as old
    m,c,parent,st=old._source(i,device)
    raw=json.loads((source/"inputs"/"issuance.json").read_text(encoding="utf8"))
    raw.update(raw["markets"][i])
    mm=engine.Market(raw,device)
    cc=engine.Contract(raw,i,mm)
    anchor=models.Policy("anchor",None)
    heads=[models.Policy("res",48.,anchor,seed=k).net for k in range(42,47)]
    net=models.Ensemble(anchor,heads,48.).to(device)
    net.load_state_dict(parent.ensemble.state_dict())
    name=source/"results"/f"{i}_weighted"/f"{block:02d}.json"
    row=json.loads(name.read_text(encoding="utf8"))
    prefix=json.loads((source/"runs"/"part"/f"{i}_weighted_{block:02d}.json").read_text(encoding="utf8"))
    if st!=prefix["state"] or row["block"]!=block:
        raise ValueError("체크포인트 불일치")
    opts=dict(u=st["u"],gate_u=st["gate_u"],inner_paths=8192,seed=42,phase="simulation",
              query_batch=row["q"],scenario_chunk=row["c"])
    policies=[old.correction.WeightedPolicy(m,c,parent,**opts),
              correction.WeightedPolicy(mm,cc,stable48.Parent(mm,cc,net),**opts)]
    new=[]
    errors=[]
    class Pair:
        k=0
        stamps=0
        def act(self,day,spot,hit,elig,h,sleeves,*,cash):
            if self.k<len(prefix["prefix"]):
                rec=prefix["prefix"][self.k]
                cols=torch.cat([spot,h,cash[:,None],hit[:,None],elig],1)
                key=hashlib.sha256(cols.cpu().numpy().tobytes()).hexdigest()
                self.stamps+=int(rec["stamp"]==key)
                self.k+=1
                if rec["day"]!=day:
                    raise ValueError("예상일 불일치")
                return spot.new_tensor(rec["target"]),None
            a,b=[pol.act(day,spot,hit,elig,h,cash=cash)[0] for pol in policies]
            new.append(dict(day=day,target=b.tolist()))
            errors.append(float((a-b).abs().max()))
            return b,None
    pol=Pair()
    z=old.study.final()[row["start"]:row["end"]]
    ledger=engine.rollout(mm,cc,pol,torch.from_numpy(z).to(device),premium=old.study.price(i+"_ens"))
    with np.load(name.with_suffix(".npz"),allow_pickle=False) as prev:
        diffs={k:float(np.abs(v.cpu().double().numpy()-prev[k].astype(float)).max())
               for k,v in ledger.items()}
    return dict(issue=i,block=block,torch=str(torch.__version__),
                device=torch.cuda.get_device_name(device) if mm.device.type=="cuda" else "cpu",
                prefix_days=pol.k,matching_stamps=pol.stamps,suffix=new,order_error=max(errors,default=0.),
                max_error=diffs)


if __name__=="__main__":
    print(json.dumps(compare(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])))

