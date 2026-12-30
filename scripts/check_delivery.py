"""수령한 ZIP을 푼 뒤 Python 표준 라이브러리만으로 배포 지문과 검증 기록을 점검합니다.

저장된 손익으로 보고서 수치를 검산합니다. 모델 재평가는 scripts.reproduce를 사용합니다.
"""
import ast
import csv
from pathlib import Path
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PARENTS=("none","a48","r42","r43","r44","r45","r46","ens")
REPORTED=("none","ens","weighted")


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def require(ok, text):
    if not ok:
        raise ValueError(text)


def evidence(records, name):
    """필수 파일이 지문 목록에서 통째로 빠져도 발견합니다."""
    require(name in records, name)
    return read(name)


def archived_pnl(name):
    """이 배포본의 1,000행 float64 손익만 읽는 최소 NPY 판독기입니다."""
    with zipfile.ZipFile(ROOT/name) as archive:
        entry=archive.getinfo("discounted_pnl.npy")
        require(entry.file_size<10000, name)
        raw=archive.read(entry)
    require(raw[:8]==b"\x93NUMPY\x01\x00", name)
    offset=10+int.from_bytes(raw[8:10],"little")
    header=ast.literal_eval(raw[10:offset].decode("ascii").strip())
    require(header["descr"]=="<f8" and header["shape"]==(1000,), name)
    values=struct.unpack("<1000d", raw[offset:])
    require(all(map(math.isfinite,values)), name)
    return values


def verify_sample(records, issues, sample):
    suffix="" if sample=="original" else "repeat/"
    base="reference/"+suffix
    log="validation/"+suffix
    review=evidence(records,base+"event_review.json")
    require(records[base+"final.npy"]==review["final_sha"] and
            records["reference/issuance.json"]==review["snapshot_sha"],base)
    require(set(review["checks"])==issues,base)
    if sample=="repeat":
        for issue in issues:
            require(base+"markets/"+issue+"_repeat.npz" in records, issue+" repeat market")
    archive=evidence(records,log+"archive.json")
    require(set(archive)==issues,log+"archive")
    parents=evidence(records,log+"parents.json")
    verified=evidence(records,log+"verified.json")
    require(set(parents)=={f"{i}_{a}" for i in issues for a in PARENTS},log+"parents")
    require(set(verified)=={f"{i}_weighted" for i in issues},log+"verified")
    ledgers={}
    pnl={}
    for i in issues:
        check=review["checks"][i]
        require(check["rows"]==1000 and check["event_sha"]==records[base+i+"_events.npz"],base+i)
        for arm in (*PARENTS,"weighted"):
            key=i+"_"+arm
            path=base+"ledger/"+key+"_final"
            meta=evidence(records,path+".json")
            ledgers[key]=meta
            require(meta["ledger_sha"]==records[path+".npz"] and
                    meta["metrics"]["paths"]==1000 and meta["shock_stream"]==review["final_stream"],path)
            require(meta["event_sha"]==ledgers[i+"_none"]["event_sha"],path)
            if arm in REPORTED:
                pnl[i,arm]=archived_pnl(path+".npz")
            row=(verified if arm=="weighted" else parents)[key]
            require(row["passed"] and row["events_equal"] and row.get("sample","original")==sample
                    and row["scores"]["paths"]==1000,log+key)
            for metric in ("mse","he_cvar99","joint"):
                require(abs(row["scores"][metric]-meta["metrics"][metric])<1e-4,log+key+" "+metric)
            for metric,limit in (("discounted_pnl",1e-3),("discounted_fees",1e-4),
                                 ("max_holding",1e-3),("redemption_worst",1e-9),("payout",1e-9)):
                require(0<=row["max_error"][metric]<limit,log+key+" "+metric)
        weighted=ledgers[i+"_weighted"]
        ensemble=ledgers[i+"_ens"]
        require(weighted["parent_ledger_sha"]==ensemble["ledger_sha"] and
                weighted["parent_sha"]==ensemble["parent_sha"],base+i+" parent")
        trace=archive[i]
        require(trace["prefix"]+trace["supplemental"]==trace["total"]==
                weighted["gate_counts"]["decisions"]==verified[i+"_weighted"]["actions"],log+i)
        require(records[base+"ledger/"+i+"_orders.npz"]==trace["original_orders_sha"],log+i+" orders")
        require(records[base+"ledger/"+i+"_suffix.npz"]==trace["sha"],log+i+" suffix")
    return review,ledgers,pnl


def verify_reports(records, sample, pnl):
    """회차별·누적 손익을 직접 사용해 상품별 평균과 전체 꼬리 평균을 구분합니다."""
    base="results/reference/"+("" if sample=="original" else sample+"/")
    def rows(name):
        require(base+name in records,base+name)
        with (ROOT/base/name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    def same(a,b):
        return math.isclose(float(a),b,rel_tol=1e-10,abs_tol=1e-10)
    def mse(values):
        return math.fsum(x*x for x in values)/len(values)
    def tail(values):
        n=len(values)//100
        return -math.fsum(sorted(values)[:n])/n
    require(base+"index.html" in records,base)
    n=2000 if sample=="combined" else 1000
    pending=set(pnl)
    for row in rows("summary.csv"):
        i=re.search(r"(\d+)회",row["contract"])
        require(i and (i[1],row["strategy"]) in pending,base+row["contract"])
        key=i[1],row["strategy"]
        pending.remove(key)
        values=pnl[key]
        require(base+"figures/"+i[1]+".svg" in records,base+i[1])
        require(len(values)==int(row["paths"])==n and same(row["mse"],mse(values)) and
                same(row["he_cvar99"],tail(values)),base+str(key))
    require(not pending,base+"summary.csv")
    pending=set(REPORTED)
    for row in rows("aggregate.csv"):
        arm=row["strategy"]
        require(row["sample"]==sample and arm in pending,base+arm)
        pending.remove(arm)
        series=[v for (_,a),v in pnl.items() if a==arm]
        pooled=[x for values in series for x in values]
        require(int(row["products"])==8 and int(row["paths_per_product"])==n and
                int(row["pooled_paths"])==8*n and same(row["mse"],mse(pooled)) and
                same(row["mean_product_cvar99"],math.fsum(map(tail,series))/8) and
                same(row["pooled_cvar99"],tail(pooled)),base+arm)
    require(not pending,base+"aggregate.csv")


def verify_samples(records,issues):
    source,a,original=verify_sample(records,issues,"original")
    extra,b,repeat=verify_sample(records,issues,"repeat")
    require(all(source[k]!=extra[k] for k in ("final_stream","seed","final_sha")),"외부 경로 중복")
    for key in a:
        require(a[key]["parent_sha"]==b[key]["parent_sha"],key+" parent")
        if key.endswith("_weighted"):
            for field in ("threshold_sha","seed","phase","inner","gate_inner","u","gate_u"):
                require(a[key][field]==b[key][field],key+" "+field)
    verify_reports(records,"original",original)
    verify_reports(records,"repeat",repeat)
    verify_reports(records,"combined",{k:original[k]+repeat[k] for k in original})
    print("8 products x 2 samples, 144 ledgers and all 3 summary reports verified")


def main():
    records=read("MANIFEST.json")
    for name,expected in records.items():
        path=(ROOT/name).resolve()
        require(path.is_relative_to(ROOT.resolve()) and path.is_file(), name)
        require(hashlib.sha256(path.read_bytes()).hexdigest()==expected, name)
    print(len(records),"files verified")
    subprocess.run([sys.executable,"-B",str(ROOT/"scripts"/"compare_sources.py"),"--verify"],check=True)
    issues=set(read("reference/issuance.json")["issues"])
    require(len(issues)==8,"계약 8종")
    verify_samples(records,issues)
    for name,n in (("cuda/parents",64),("prices",8),
                   ("tail_parity",8),("issue_actions",8)):
        rows=evidence(records,"validation/"+name+".json")
        require(len(rows)==n and all(row["passed"] for row in rows.values()),name)
        require({k.split("_")[0] for k in rows}==issues,name)
    training=evidence(records,"validation/training_parity.json")
    require(len(training["results"])==48 and
            all(max(r["maximum_absolute_error"].values())==0 for r in training["results"]),"training")
    for name,digest in training["delivery"].items():
        require(records["els/"+name]==digest,name)
    notebooks=evidence(records,"notebooks/executions.json")
    require(len(notebooks)==12 and all(row["passed"] for row in notebooks.values()),"notebooks")
    for name,info in notebooks.items():
        cells=[x for x in read("notebooks/"+name)["cells"] if x["cell_type"]=="code"]
        require(len(cells)==info["cells"] and all(x["execution_count"] for x in cells), name)
        require(not any(out["output_type"]=="error" for c in cells for out in c["outputs"]), name)
    archive=read("validation/archive.json")
    parity=read("validation/tail_parity.json")
    for i,row in archive.items():
        require(parity[i]["orders"]==row["supplemental"],i)
    grouped=evidence(records,"validation/grouped.json")
    print("Previous local-GPU tail diagnostic before original-device recovery (not the ledger check):",sum(v["passed"] for v in grouped.values()),"/ 8")
    print("Verified trace replay: original 8 / 8 and repeat 8 / 8")
    print("Package integrity OK. This command reads evidence, it does not retrain the models.")


if __name__=="__main__":
    main()
