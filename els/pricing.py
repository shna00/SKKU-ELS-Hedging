"""발행 헤징 자본을 정합니다. 실제 계약 지급 규칙을 가격·학습·교정에 공통 적용합니다."""
import hashlib
import json
import math
import numpy as np
import torch

from . import engine
from .metrics import seed_for


def request(m, c):
    """가격팀 연동에 사용하는 계약·시장 지문. 외부 가격을 다른 계약에 쓰지 않습니다."""
    data = dict(issue=c.issue, terms=c.terms, market=m.snapshot, unit=100,
                as_of=m.dates[0], purpose="issue_pricing")
    data["request_id"] = hashlib.sha256(json.dumps(data, sort_keys=True,
                                         ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return data


def price(m, c, *, method="monte_carlo", paths=262144, batch=4096, seed=42,
          stream="issue-price", initial_premium=None, provider=None):
    """price(...)[‘premium’]은 액면 100당 발행일 금액입니다. 표준오차는 대칭쌍 기준입니다.

    provider는 한양대 팀의 환경에서 요청 사전을 받아 가격과 적용 약관 확인 정보를
    돌려주는 함수입니다. 지급식이나 지급일이 다르면 외부 추정치를 바로 채택하지 않습니다.
    """
    if m.as_of_day != 0:
        raise ValueError("발행 프리미엄은 최초 시장 상태에서만 산출합니다.")
    if method == "manual":
        if initial_premium is None:
            raise ValueError("발행일 초기 자본을 입력하세요.")
        v = float(initial_premium)
        if not math.isfinite(v) or v <= 0:
            raise ValueError("초기 자본은 양수여야 합니다.")
        return dict(premium=v, se=None, method=method)
    if m.measure != "risk_neutral":
        from .config import risk_neutral
        m, c = risk_neutral(m, c)
    if method == "hanyang_deeponet":
        req = request(m, c)
        if not callable(provider):
            raise ValueError("검증을 마친 가격 제공 함수가 필요합니다. 자동 대체는 하지 않습니다.")
        q = provider(req)
        if not isinstance(q,dict) or not {"request_id","price","face"} <= set(q):
            raise ValueError("가격 응답에 요청 지문, 가격, 액면이 필요합니다.")
        if not (q["request_id"] == req["request_id"] and q.get("terms_verified") is True
                and q.get("payment_dates_verified") is True and q.get("model_version")
                and 0 < float(q["face"]) < math.inf and 0 < float(q["price"]) < math.inf):
            raise ValueError("외부 이론가의 계약·지급일·단위·버전 검증에 실패했습니다.")
        return dict(method=method,premium=100*float(q["price"])/float(q["face"]),
                    se=None,model_version=q["model_version"],request_id=q["request_id"])
    if method != "monte_carlo" or paths < 4 or batch < 2 or paths % 2 or batch % 2:
        raise ValueError("가격 산출 방식 및 짝수 경로 수를 확인하세요.")
    rng = np.random.Generator(np.random.PCG64(seed_for(seed, stream)))
    pvs = []
    with torch.no_grad():
        for start in range(0, paths, batch):
            n = min(batch, paths-start)
            raw = rng.standard_normal((n//2, m.steps, m.dim))
            z = np.stack([raw, -raw], axis=1).reshape(n,m.steps,m.dim)
            vals = engine.price_samples(m,c,torch.from_numpy(z).to(m.device))
            legs = sum(x for k,x in vals.items() if k != "whole")
            if not torch.allclose(vals["whole"], legs, atol=1e-9, rtol=1e-12):
                raise ArithmeticError("전체 계약과 분해 지급액이 다릅니다.")
            pvs.append(vals["whole"].cpu().numpy())
    pv = np.concatenate(pvs)
    pair = pv.reshape(-1,2).mean(1)
    if not np.isfinite(pv).all() or np.any(pv < 0):
        raise ArithmeticError("비정상 지급액")
    return dict(method=method,premium=float(pair.mean()),se=float(pair.std(ddof=1)/np.sqrt(len(pair))),
                paths=paths,stream=stream,seed=seed,source_sha=hashlib.sha256(pv.astype("<f8").tobytes()).hexdigest())
