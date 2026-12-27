"""독립 초기 가격 8종을 각 262,144경로에서 다시 산출합니다."""
from els import engine,pricing,reference as ref
from els.metrics import read,save_json
import torch

def main():
    torch.set_num_threads(3)
    expected=read(ref.REF/"prices.json")
    result={}
    for i in ref.ISSUES:
        m,c=engine.load(i,"cpu")
        v=pricing.price(m,c,stream="ens8-price-v1")
        e=expected[i]
        v["error"]=abs(v["premium"]-e["premium"])
        v["error_se"]=abs(v["se"]-e["se"])
        v["identical_pv_sha"]=v["source_sha"]==e["source_sha"]
        v["passed"]=max(v["error"],v["error_se"])<1e-10
        print(i,v,flush=True)
        result[i]=v
        save_json(ref.ROOT/'validation/prices.json',result)
    if not all(v['passed'] for v in result.values()): raise ArithmeticError("MC")
if __name__=='__main__':main()
