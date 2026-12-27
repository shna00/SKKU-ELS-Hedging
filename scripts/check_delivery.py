"""수령한 ZIP을 푼 뒤 Python 표준 라이브러리만으로 배포 지문과 검증 기록을 점검합니다.

새로운 수치 계산을 하지 않습니다. 실제 재평가는 scripts.reproduce를 사용합니다.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def require(ok, text):
    if not ok:
        raise ValueError(text)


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
    for name,n in (("parents",64),("cuda/parents",64),("prices",8),("verified",8),
                   ("tail_parity",8),("issue_actions",8)):
        rows=read("validation/"+name+".json")
        require(len(rows)==n and all(row["passed"] for row in rows.values()),name)
        require({k.split("_")[0] for k in rows}==issues,name)
    training=read("validation/training_parity.json")
    require(len(training["results"])==48 and
            all(max(r["maximum_absolute_error"].values())==0 for r in training["results"]),"training")
    for name,digest in training["delivery"].items():
        require(records["els/"+name]==digest,name)
    notebooks=read("notebooks/executions.json")
    require(len(notebooks)==12 and all(row["passed"] for row in notebooks.values()),"notebooks")
    for name,info in notebooks.items():
        cells=[x for x in read("notebooks/"+name)["cells"] if x["cell_type"]=="code"]
        require(len(cells)==info["cells"] and all(x["execution_count"] for x in cells), name)
        require(not any(out["output_type"]=="error" for c in cells for out in c["outputs"]), name)
    archive=read("validation/archive.json")
    for i,row in archive.items():
        require(row['prefix']+row['supplemental']==row['total'],i)
        require(records["reference/ledger/"+i+"_orders.npz"]==row["original_orders_sha"],i)
        require(records["reference/ledger/"+i+"_suffix.npz"]==row["sha"],i)
        require(read("validation/tail_parity.json")[i]["orders"]==row["supplemental"],i)
    grouped=read("validation/grouped.json")
    print("Historical rerun using local grouping:",sum(v["passed"] for v in grouped.values()),"/ 8")
    print("Verified trace replay including original-device recovery: 8 / 8")
    print("Package integrity OK. This command reads evidence, it does not retrain the models.")


if __name__=="__main__":
    main()
