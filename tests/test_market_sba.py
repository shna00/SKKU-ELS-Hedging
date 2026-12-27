"""선택형 원천자료 재검산.

기업 내부의 원천 데이터가 있는 경우에만 아래 스크립트를 별도로 실행한다.
python -m tests.test_market_sba --data DIR --out validation/calibration8.json
일반 unittest 검증에는 자료가 필요 없다. 파일 사본과 원본 경로를 출력물에 담지 않는다.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy
import torch

from els import calibration, engine


def compare(data):
    source = engine.SNAPSHOT
    records = json.loads(source.read_text(encoding="utf8"))["markets"]
    if len(records) != 8:
        raise ValueError("대표상품 8개가 모두 필요합니다.")
    summary = {}
    for code, raw in records.items():
        m, c = engine.load(code)
        obs = calibration.from_sba(data, m.dates[0], m.assets, raw["dividend_proxies"])
        curve = obs["zero_curve"]
        n = len(raw["curve_times"])

        def max_error(left, right):
            left, right = np.asarray(left), np.asarray(right)
            if left.shape != right.shape:
                raise ValueError(f"{code} 기준 입력과 추정치의 차원 불일치")
            return float(np.max(np.abs(left - right)))

        errors = {k: max_error(raw[k], obs[k]) for k in ["sigma","q","corr"]}
        errors["tenors"] = max_error(raw["curve_times"], curve["tenors"][:n])
        errors["log_discounts"] = max_error(raw["curve_log_discounts"], curve["log_discounts"][:n])
        summary[code] = {"as_of": m.dates[0], "curve_knots_checked": n,
                         "max_abs_error": errors,
                         "pass": all(x <= 1e-12 for x in errors.values())}
    return {"task": "SBA to issuance.json (market parameters only)",
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "software": dict(python=sys.version.split()[0], torch=torch.__version__,
                             numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
            "tolerance": 1e-12, "products": summary, "pass": all(s["pass"] for s in summary.values())}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = compare(args.data)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf8")
    print(text)
    if not result["pass"]:
        raise SystemExit(1)
