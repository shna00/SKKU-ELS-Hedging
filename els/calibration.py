"""시장 입력을 한양대 가격 모형의 단위로 조립한다.

기준은 PI-DeepONet-ELS seed-ensemble-261215의 120거래일 EWMA, 자산 쌍별 상관,
월별 CD 91일과 일별 IRS, LSEG 연속 배당률이다. 대표 8종의 엄격한 규약대로
120개 수익률이 없거나 상관행렬이 양의 정부호가 아니면 임의 보정하지 않는다.

기준일 이전에 실제로 이용 가능했던 자료를 사용해야 한다. 종가가 과거 날짜라도
오늘 뒤늦게 수정된 값이라면 당시의 예측 실험에 적합하지 않다. 원천 제공자가
해당 자료의 공표 시각과 버전을 확인하고 이 모듈에 넘겨야 한다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def bootstrap(cd, swaps):
    """월평균 CD 단리와 원화 IRS(분기 고정)의 par 금리로 로그 할인곡선을 만든다.

    cd는 연율 소수다. swaps의 키는 1, 2, ... 또는 '1Y', '2Y', ... 이다.
    고정 금리 s인 스왑에서 (s/4) * Σ D(t_j) + D(T) = 1이 성립해야 한다.
    미지수 log D(T) 하나씩을 만기가 짧은 순서로 풀며 중간값은 선형 보간한다.
    """
    if not np.isfinite(cd) or 1 + cd * 91 / 365 <= 0:
        raise ValueError("유효한 CD 91일 금리가 필요합니다.")
    times = [0., 91 / 365]
    log_df = [0., float(-np.log1p(cd * times[1]))]
    quotes = sorted((float(str(k).upper().removesuffix("Y")), float(v))
                    for k, v in swaps.items() if not pd.isna(v))
    if not quotes:
        raise ValueError("유효한 IRS 금리가 필요합니다.")
    for t, quote in quotes:
        if not (times[-1] < t <= 100 and (4*t).is_integer() and np.isfinite(quote)):
            raise ValueError("분기 단위 IRS의 만기와 금리를 확인하세요.")
        payments = np.arange(1, int(4*t) + 1) / 4

        def par_difference(last):
            df = np.exp(np.interp(payments, times + [t], log_df + [last]))
            return quote * df.sum() / 4 + df[-1] - 1

        last = brentq(par_difference, -.5*t, .2*t, xtol=1e-15)
        log_df.append(float(last))
        times.append(t)
    # 지급일이 입력 곡선의 끝을 벗어나면 engine에서 거부한다. 임의 외삽은 하지 않는다.
    return {"tenors": times, "log_discounts": log_df}


def _history(frame, before):
    x = frame.copy()
    x.index = pd.to_datetime(x.index, errors="raise")
    if x.index.has_duplicates or x.index.hasnans or x.index.tz is not None:
        raise ValueError("중복·누락이나 시간대가 없는 현지 날짜 인덱스가 필요합니다.")
    x = x.loc[x.index < before].sort_index().astype(float)
    if x.empty:
        raise ValueError("기준일 이전 자료가 없습니다.")
    return x


def calibrate(as_of, closes, krx_dates, yields, cd, irs):
    """기준일 전까지의 시장 자료로 config.load 또는 refresh용 부분 사전을 반환한다.

    closes와 yields는 날짜를 인덱스로 하며 같은 자산명이 열인 DataFrame이다.
    자산 휴장일은 결측값으로 유지한다. yields는 연속 연율 소수(0.025 = 2.5%).
    krx_dates는 한국 영업일 목록, cd는 월별 Series, irs는 만기별 열을 가진
    일별 DataFrame이다. CD와 IRS도 연율 소수다. 날짜 당일 관측값은 쓰지 않는다.
    출력 자산 순서는 closes의 열 순서다. 배당 프록시 선택은 사용자가 검증한다.
    """
    day = pd.Timestamp(as_of).normalize()
    prices = _history(closes, day)
    if not len(prices.columns) or prices.columns.has_duplicates:
        raise ValueError("중복 없이 자산명을 지정하세요.")
    div = _history(yields, day)[prices.columns]
    kr = pd.DatetimeIndex(krx_dates).sort_values()
    if kr.has_duplicates or kr.hasnans:
        raise ValueError("잘못된 KRX 영업일 목록입니다.")
    kr = kr[kr < day]
    if len(kr) < 120:
        raise ValueError("기준일 이전 KRX 120영업일이 필요합니다.")

    def iso(value):
        return value.date().isoformat()

    sigmas, qs, rets, metadata = [], [], [], {}
    for name in prices:
        # 자신의 거래일 기준으로 수익률을 먼저 계산한다. 공통 달력으로 채우면
        # 해외 시장 휴일의 0 수익률이 끼어 변동성이 과소 추정될 수 있다.
        px = prices[name].dropna()
        if len(px) < 121 or not np.isfinite(px).all() or (px <= 0).any():
            raise ValueError(f"{name}에는 유효한 종가 121개 이상이 필요합니다.")
        v = np.log(px).diff().dropna()
        rets.append(v.loc[v.index >= kr[-120]])
        window = v.tail(120)
        sigma = float(window.ewm(alpha=1-.99, adjust=True).std().iloc[-1] * np.sqrt(252))
        if not 0 < sigma < float("inf"):
            raise ValueError(f"{name} 변동성이 0이거나 유한하지 않습니다.")
        sigmas.append(sigma)
        obs = div[name].dropna()
        if obs.empty or not np.isfinite(obs.iloc[-1]):
            raise ValueError(f"{name}의 기준일 이전 연속 배당률이 없습니다.")
        # 대표 발행일 자료의 float32 한 번 반올림 규약을 유지한다.
        qs.append(float(np.float32(obs.iloc[-1])))
        metadata[str(name)] = {"first_return": iso(window.index[0]), "last_close": iso(px.index[-1]),
                               "q_date": iso(obs.index[-1]), "q_age_days": (day - obs.index[-1]).days}

    returns = pd.concat(rets, axis=1, sort=True)
    corr = returns.corr(min_periods=60).to_numpy().clip(-.999, .999)
    if not np.isfinite(corr).all():
        raise ValueError("각 자산 쌍에 겹치는 유효 수익률이 60일 이상 필요합니다.")
    np.fill_diagonal(corr, 1.)
    if np.linalg.eigvalsh(corr)[0] <= 0:
        raise ValueError("쌍별 상관 추정치가 양의 정부호가 아닙니다. 입력 자료를 확인하세요.")
    overlap = returns.notna().to_numpy(dtype=np.int32)

    # CD는 월평균이다. 기준 월이 끝나지 않아 이번 달의 평균은 사용할 수 없다.
    cd_rows = _history(cd, day.replace(day=1)).dropna()
    swap_rows = _history(irs, day).dropna(how="all")
    if cd_rows.empty or swap_rows.empty or (day - swap_rows.index[-1]).days > 14:
        raise ValueError("전월 이전의 CD와 기준일 전 14일 이내 IRS가 필요합니다.")
    curve = bootstrap(float(cd_rows.iloc[-1]), swap_rows.iloc[-1])
    notes = {"kr_begin": iso(kr[-120]), "kr_end": iso(kr[-1]), "assets": metadata,
             "overlap_days": (overlap.T @ overlap).tolist(), "cd_date": iso(cd_rows.index[-1]),
             "irs_date": iso(swap_rows.index[-1]), "order": list(map(str, prices.columns))}
    return dict(as_of=iso(day), sigma=sigmas, corr=corr.tolist(), q=qs,
                zero_curve=curve, calibration=notes)


def from_sba(data, as_of, assets, dividend_proxies, *, krx="KRD020020016"):
    """SBA 형식 자료가 있는 PC에서 사용한다. data는 raw 및 share_underlyings_v2의 상위 폴더.

    assets와 dividend_proxies의 순서를 맞춘다. 지수별 연속 배당률은 확인된
    ETF 대용치의 Dividend_Yield_pct를 소수로 바꾼다. 파일을 외부로 송신하지 않는다.
    아래 함수의 결과를 market에 병합할 때 assets와 issue_closes는 별도로 제공한다.
    """
    if len(assets) != len(dividend_proxies) or len(assets) != len(set(assets)):
        raise ValueError("기초자산과 배당 프록시를 같은 순서로 한 쌍씩 지정하세요.")
    base = Path(data)
    folder = base / "share_underlyings_v2" / "data"
    rates = base / "raw" / "rates"

    def read(code, field):
        if not code or Path(code).name != code or "/" in code or "\\" in code:
            raise ValueError("파일 경로가 아닌 종목코드만 입력하세요.")
        table = pd.read_csv(folder / (code + ".csv"), usecols=["Date", field],
                            index_col="Date", parse_dates=["Date"])
        return table[field].dropna()

    def quote(filename, index):
        tab = pd.read_parquet(rates / filename, engine="pyarrow")
        if index in tab.columns:
            return tab.set_index(index)
        if tab.index.name != index:
            raise ValueError("금리 표의 날짜 열을 확인하세요.")
        return tab

    close = pd.DataFrame({key: read(key, "Close_Adj") for key in assets})
    q = pd.DataFrame({key: read(proxy, "Dividend_Yield_pct") for key, proxy
                      in zip(assets, dividend_proxies)}) / 100
    cd = quote("krw_curve.parquet", "date")["m3"] / 100
    swaps = quote("irs_bondweb.parquet", "base")
    irs = swaps[[col for col in swaps if str(col).endswith("Y") and str(col)[:-1].isdecimal()]] / 100
    result = calibrate(as_of, close, read(krx, "Close_Adj").index, q, cd, irs)
    result["calibration"]["dividend_proxies"] = list(dividend_proxies)
    return result
