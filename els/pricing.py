"""발행 헤징 자본을 정합니다. 실제 계약 지급 규칙을 가격·학습·교정에 공통 적용합니다."""
from copy import deepcopy
import hashlib
import json
import math
import numpy as np
import torch

from . import engine
from .metrics import seed_for


def request(m, c):
    """가격팀 연동에 사용하는 계약·시장 지문. 외부 가격을 다른 계약에 쓰지 않습니다."""
    # CLI와 Python, 견적 검증이 같은 발행일 스냅샷을 사용해야 합니다.
    # mu: null은 수익률 전망이 없어도 키 자체가 남으므로 measure만 비교하면 안 됩니다.
    from .config import risk_neutral
    m, c = risk_neutral(m, c)
    data = dict(issue=c.issue, terms=deepcopy(c.terms), market=deepcopy(m.snapshot), unit=100,
                as_of=m.dates[0], purpose="issue_pricing")
    data["request_id"] = hashlib.sha256(json.dumps(data, sort_keys=True,
                                         ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return data


def _amount(value, field):
    """JSON의 true가 숫자 1로 변환되는 등 잘못된 견적을 차단합니다."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field}에 참·거짓을 입력할 수 없습니다.")
    try:
        amount = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field}의 숫자 형식을 확인하세요.") from exc
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError(f"{field}에는 유한한 양수가 필요합니다.")
    return amount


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
        v = _amount(initial_premium, "초기 자본")
        return dict(premium=v, se=None, method=method)
    if method == "hanyang_deeponet":
        req = request(m, c)
        if not callable(provider):
            raise ValueError("검증을 마친 가격 제공 함수가 필요합니다. 자동 대체는 하지 않습니다.")
        # 외부 콜백이 요청 자체를 수정해도 검증 기준은 그대로 보존합니다.
        q = provider(deepcopy(req))
        if not isinstance(q,dict) or not {"request_id","price","face"} <= set(q):
            raise ValueError("가격 응답에 요청 지문, 가격, 액면이 필요합니다.")
        if not (q["request_id"] == req["request_id"] and q.get("terms_verified") is True
                and q.get("payment_dates_verified") is True
                and isinstance(q.get("model_version"), str) and q["model_version"].strip()):
            raise ValueError("외부 이론가의 계약·지급일·단위·버전 검증에 실패했습니다.")
        amount = _amount(q["price"], "견적 가격")
        face = _amount(q["face"], "견적 액면")
        # 큰 액면에서 100 * price가 먼저 넘치지 않도록 기존 연산의 예외만 보정합니다.
        premium = 100 * amount / face
        if not math.isfinite(premium):
            premium = (amount / face) * 100
        return dict(method=method,premium=_amount(premium, "액면 100 환산가"),
                    se=None,model_version=q["model_version"],request_id=q["request_id"])
    if m.measure != "risk_neutral":
        from .config import risk_neutral
        m, c = risk_neutral(m, c)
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
