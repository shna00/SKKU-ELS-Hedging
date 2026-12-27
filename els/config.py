"""한 계약의 입력 파일을 검증하고 학습·발행·운용 시점별로 시장을 구성한다.

날짜는 YYYY-MM-DD. 현금은 액면 100당, 가격은 원래 종가, 금리와 배당은 연율
소수(예: 0.03), 거래비용은 편도 bp(예: 3). 수수료는 여기서 단 한 번 환산한다.
설정은 원본 대신 사본에서만 수정한다. 기업의 정식 운용에는 calendar를 명시한다.
"""
from collections.abc import Mapping
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import yaml

from .engine import Contract, Market


def _iso(value):
    """YAML이 숫자형 날짜를 자동 인식하더라도 내부 자료형은 ISO 문자열로 고정한다."""
    return date.fromisoformat(str(value)).isoformat()


def _positive(value, name):
    n = float(value)
    if not 0 < n < float("inf"):
        raise ValueError(f"{name}은 유한한 양수여야 합니다.")
    return n


def _keys(data, allowed, section):
    unknown = set(data) - set(allowed)
    if unknown:
        raise ValueError(f"{section}에서 지원하지 않는 항목: {unknown}")


def _curve(spec):
    """연속복리 제로금리 z(T)를 로그 할인계수 −T z(T)로 바꾼다."""
    _keys(spec, ["tenors", "rates", "log_discounts"], "zero_curve")
    if ("rates" in spec) == ("log_discounts" in spec):
        raise ValueError("rates와 log_discounts 중 정확히 하나를 지정하세요.")
    t = np.asarray(spec["tenors"], float)
    v = np.asarray(spec.get("rates", spec.get("log_discounts")), float)
    if (t.ndim != 1 or not len(t) or t.shape != v.shape or t[0] < 0 or t[-1] <= 0
            or np.any(np.diff(t) <= 0) or not np.isfinite([t, v]).all()):
        raise ValueError("금리곡선의 만기 순서와 금리 개수를 확인하세요.")
    logdf = -t * v if "rates" in spec else v
    if t[0] != 0:
        t, logdf = np.r_[0., t], np.r_[0., logdf]
    if logdf[0] != 0:
        raise ValueError("기준일 할인계수는 1이어야 합니다.")
    return t.tolist(), logdf.tolist()


def _forecast(rows, stamp):
    """현재까지 작성된 전망만 수용한다. from_date~다음 변경일 전의 구간에 적용한다."""
    result = []
    for x in rows:
        _keys(x, ["as_of", "from_date", "sigma", "q", "corr", "mu"], "forecast")
        x = dict(x, as_of=_iso(x["as_of"]), from_date=_iso(x["from_date"]))
        if x["as_of"] > stamp or x["from_date"] < stamp:
            raise ValueError("미래에 작성된 전망이나 과거 구간을 소급한 전망입니다.")
        result.append(x)
    return result


def _terms(product):
    _keys(product, ["name", "isin", "issue_date", "maturity_date", "reference_prices",
                    "reference_date", "currency", "notional", "ki_barrier", "ki_comparison",
                    "schedule", "annual_coupon", "initial_low"], "product")
    t = dict(product)
    t["isin"] = str(t.get("isin", t["name"]))
    t["issue_date"] = _iso(t["issue_date"])
    t["reference_date"] = _iso(t.get("reference_date", t["issue_date"]))
    if t["reference_date"] > t["issue_date"]:
        raise ValueError("미래 기준가격은 알 수 없습니다.")
    if "initial_low" in t:
        # 기준일과 발행일이 다를 때만 사용. 관측을 시작한 후 발행 전까지의 최저 비율이다.
        if t["reference_date"] >= t["issue_date"]:
            raise ValueError("발행일부터 관측하는 계약에 과거 저점을 입력할 수 없습니다.")
        t["initial_low"] = _positive(t["initial_low"], "initial_low")
    t["reference_prices"] = [_positive(x, "reference_prices") for x in t["reference_prices"]]
    t["notional"] = _positive(t.get("notional", 100), "notional")
    t["face"] = 100
    t.setdefault("ki_barrier", None)
    if t["ki_barrier"] is not None:
        t["ki_barrier"] = _positive(t["ki_barrier"], "ki_barrier")
    if t.get("ki_comparison", "strict_below") not in ("strict_below", "at_or_below"):
        raise ValueError("지원하는 KI 비교 방식은 strict_below와 at_or_below입니다.")
    if not t.get("schedule"):
        raise ValueError("마지막 평가 회차를 포함하는 schedule이 필요합니다.")
    prev = t["issue_date"]
    for j, row in enumerate(t["schedule"]):
        _keys(row, ["date", "payment_date", "barrier", "amount", "lizard_barrier",
                    "lizard_amount"], f"schedule[{j}]")
        row["date"] = _iso(row["date"])
        row["payment_date"] = _iso(row.get("payment_date", row["date"]))
        if not prev < row["date"] <= row["payment_date"]:
            raise ValueError("평가일은 증가해야 하며 지급일은 평가일보다 빠를 수 없습니다.")
        prev = row["date"]
        row["barrier"] = _positive(row["barrier"], "barrier")
        if "amount" not in row:
            # 실제 공시 약관에는 반올림 등이 있으므로 회차별 amount를 우선한다.
            # 단순 예제만 ACT/365 단리로 평가일까지의 쿠폰을 자동 계산한다.
            days = (date.fromisoformat(prev) - date.fromisoformat(t["issue_date"])).days
            if "annual_coupon" not in t:
                raise ValueError("amount 또는 annual_coupon이 필요합니다.")
            row["amount"] = 100 * (1 + float(t["annual_coupon"]) * days / 365)
        row["amount"] = _positive(row["amount"], "amount")
        if ("lizard_barrier" in row) != ("lizard_amount" in row):
            raise ValueError("리자드 배리어와 지급액은 함께 입력해야 합니다.")
        if "lizard_barrier" in row:
            row["lizard_barrier"] = _positive(row["lizard_barrier"], "lizard_barrier")
            row["lizard_amount"] = _positive(row["lizard_amount"], "lizard_amount")
            if row["lizard_barrier"] >= row["barrier"] or j == len(t["schedule"]) - 1:
                raise ValueError("리자드는 만기 전이며 정규 기준보다 낮은 구조만 지원합니다.")
    if "maturity_date" in t and _iso(t["maturity_date"]) != prev:
        raise ValueError("maturity_date는 최종 평가일과 일치해야 합니다.")
    t["maturity_date"] = prev
    return t


def _calendar(spec, terms, d):
    """공통 헤지일과 각 자산별 관측 가능일을 분리한다."""
    _keys(spec, ["dates", "hedge_days", "open_masks"], "calendar")
    start, end = terms["issue_date"], terms["maturity_date"]
    if "dates" in spec:
        days = [_iso(x) for x in spec["dates"]]
    else:
        # 휴장일 정보 없는 교육용 예제. 주말 외의 국가별 휴장일은 추정하지 않는다.
        day, final = date.fromisoformat(start), date.fromisoformat(end)
        days = []
        while day <= final:
            if day.weekday() < 5:
                days.append(day.isoformat())
            day += timedelta(days=1)
    if not days or days[0] != start or days[-1] != end or sorted(set(days)) != days:
        raise ValueError("거래일 달력은 발행일부터 마지막 평가일까지 오름차순이어야 합니다.")
    masks = np.asarray(spec.get("open_masks", np.ones((len(days), d), dtype=bool)))
    if masks.shape != (len(days), d) or masks.dtype != bool:
        raise ValueError("open_masks는 [날짜, 자산] 모양의 불리언 표입니다.")
    hedge = np.asarray(spec.get("hedge_days", masks.all(axis=1)))
    if hedge.shape != (len(days),) or hedge.dtype != bool or (hedge & ~masks.all(axis=1)).any():
        raise ValueError("모든 자산을 거래할 수 있는 날짜만 hedge_days로 지정하세요.")
    if not hedge[0] or any(r["date"] not in days or not hedge[days.index(r["date"])]
                            for r in terms["schedule"]):
        raise ValueError("발행일과 평가일은 공통 거래일이어야 합니다.")
    return dict(dates=days, open_masks=masks.tolist(), hedge_days=hedge.tolist())


def _build(raw, name, terms, device):
    market = Market(raw, device)
    return market, Contract(dict(raw, issues={name: terms}), name, market)


def load(path_or_mapping, device="cpu"):
    """명시적 날짜 기반 YAML 또는 같은 형식의 dict에서 (시장, 계약)을 만든다."""
    if isinstance(path_or_mapping, Mapping):
        spec = deepcopy(dict(path_or_mapping))
    else:
        spec = yaml.safe_load(Path(path_or_mapping).read_text(encoding="utf-8-sig"))
    _keys(spec, ["product", "market", "calendar", "trading", "forecast", "training"],
          "root")
    t = _terms(spec["product"])
    m = dict(spec["market"])
    _keys(m, ["assets", "issue_closes", "sigma", "q", "corr", "zero_curve", "calibration",
              "as_of", "mu"], "market")
    if list(m.get("calibration", {}).get("order", m["assets"])) != list(m["assets"]):
        raise ValueError("보정 자료와 기초자산 순서를 일치시키세요.")
    stamp = t["issue_date"]
    if _iso(m.pop("as_of", stamp)) > stamp:
        raise ValueError("발행일 이후에 작성된 시장 정보입니다.")
    if len(m["assets"]) != len(t["reference_prices"]):
        raise ValueError("기초자산 목록과 기준가격의 순서·개수를 확인하세요.")
    m.setdefault("issue_closes", list(t["reference_prices"]))
    m.update(_calendar(spec.get("calendar", {}), t, len(m["assets"])))
    m["notional"] = t["notional"]
    m["curve_times"], m["curve_log_discounts"] = _curve(m.pop("zero_curve"))
    m["forecast"] = _forecast(spec.get("forecast", []), stamp)
    if "mu" in m:
        mu = m.pop("mu")
        if m["forecast"] and m["forecast"][0]["from_date"] == stamp:
            m["forecast"][0].setdefault("mu", mu)
        else:
            m["forecast"].insert(0, dict(as_of=stamp, from_date=stamp, mu=mu))
    rules = spec.get("trading", {})
    _keys(rules, ["proportional_cost_bps", "position_limit", "execution"], "trading")
    if rules.get("execution", "same_close") != "same_close":
        raise ValueError("검증된 당일 종가 체결만 지원합니다.")
    m["fee"] = (np.asarray(rules.get("proportional_cost_bps", 3.), float) / 10000).tolist()
    m["cap"] = rules.get("position_limit", 48.0)
    _keys(spec.get("training", {}), ["lambda"], "training")
    m["lam"] = spec.get("training", {}).get("lambda", 1.15)
    return _build(m, str(t["name"]), t, device)


def risk_neutral(m, c):
    """발행 시 물리적 전망 mu만 제거하고 곡선·배당·상관·변동성은 유지한다."""
    if m.as_of_day != 0:
        raise ValueError("갱신된 시장으로 발행 프리미엄을 다시 계산할 수 없습니다.")
    raw = deepcopy(m.snapshot)
    for row in raw.get("forecast", []):
        row.pop("mu", None)
    return _build(raw, c.issue, deepcopy(c.terms), m.device)


def refresh(m, c, day, asof):
    """해당 날짜의 관측까지 확정된 후 미래 구간만 교체한다. 기존 장부는 덮어쓰지 않는다.

    새 전망 목록을 명시하지 않으면 기존 만기별 전망은 그대로 유지한다. forecast=[]
    이면 현재값으로 고정한다. 새 곡선의 만기는 오늘부터 계산한다. 과거 할인계수는
    유지하고 미래는 D(0,오늘) * D(오늘,T)로 연결해 같은 발행일 단위로 비교한다.
    반환값은 앞으로의 조건부 시장·계약 사본이다. 당일 이전을 새 시장으로 재생하지 않는다.
    """
    if not m.as_of_day <= day < c.T:
        raise ValueError("갱신일은 최근 관측 이후 계약 존속 중이어야 합니다.")
    row = deepcopy(asof)
    _keys(row, ["as_of", "sigma", "q", "corr", "zero_curve", "mu", "forecast", "calibration"],
          "asof")
    stamp = _iso(row["as_of"])
    if stamp != m.dates[day]:
        raise ValueError("관측일과 운용일이 일치하지 않습니다.")
    raw = deepcopy(m.snapshot)
    raw["as_of"] = stamp
    if "zero_curve" in row:
        # 과거 할인계수 전체를 보존한다. 오늘 이후만 새로 입력받은 곡선으로 보간한다.
        t, v = _curve(row.pop("zero_curve"))
        elapsed = m.years(stamp)
        p = m._times < elapsed
        raw["curve_times"] = list(map(float, m._times[p])) + [elapsed + a for a in t]
        old = float(np.interp(elapsed, m._times, m._logs))
        raw["curve_log_discounts"] = list(map(float, m._logs[p])) + [old + a for a in v]
    if "calibration" in row:
        if list(row["calibration"].get("order", m.assets)) != list(m.assets):
            raise ValueError("갱신할 보정 자료의 자산 순서를 확인하세요.")
        raw["calibration"] = row.pop("calibration")
    previous = raw.get("forecast", [])
    future = ([r for r in previous if r["from_date"] > stamp] if "forecast" not in row
              else _forecast(row.pop("forecast"), stamp))
    current = next((r.copy() for r in previous if r["from_date"] == stamp), {})
    current.update(row, from_date=stamp, as_of=stamp)
    if future and future[0]["from_date"] == stamp:
        current.update(future.pop(0))
    raw["forecast"] = [r for r in previous if r["from_date"] < stamp] + [current] + future
    return _build(raw, c.issue, deepcopy(c.terms), m.device)
