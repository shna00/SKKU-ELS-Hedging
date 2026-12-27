"""계약 관측과 자금계정을 한 곳에서 처리하는 기준 구현.

시장 가격은 발행일 100으로 환산한 거래 가격이다. 반면 녹인과 상환은 약관상
최초 기준가격을 분모로 판정한다. 발행일 종가와 기준가격이 다르면 두 값을
구분해야 한다. 모든 금액은 액면 100당 표시하며 금리·비용률은 소수다.
"""
from copy import deepcopy
from datetime import date
import json
from pathlib import Path

import numpy as np
import torch


FEE = 0.0003
FACE = 100.
SNAPSHOT = Path(__file__).resolve().parents[1] / "reference" / "issuance.json"
REGULAR, LIZARD, MATURITY_NORMAL, MATURITY_LOSS = 1, 2, 3, 4


class Market:
    def __init__(self, raw, device):
        # 모델 재사용 검사에 쓰는 입력 사본이다. 다른 상품의 약관은 포함하지 않는다.
        self.snapshot = deepcopy({k: v for k, v in raw.items()
                                  if k not in ("markets", "issues", "source_sha256", "provenance")})
        self.dates = tuple(raw["dates"])
        self.origin = date.fromisoformat(self.dates[0])
        self.assets = tuple(raw["assets"])
        self.dim = len(self.assets)
        self.issue_closes = tuple(raw["issue_closes"])
        self.notional = float(raw.get("notional", FACE))
        self.lam = float(raw.get("lam", 1.15))
        self.steps = len(self.dates)-1
        self.as_of = raw.get("as_of", self.dates[0])
        self.as_of_day = self.dates.index(self.as_of)
        if (self.dim < 1 or len(set(self.assets)) != self.dim or self.steps < 1 or
                any(a >= b for a,b in zip(self.dates,self.dates[1:]))):
            raise ValueError("자산명과 시장 날짜의 중복 및 순서를 확인하세요.")
        self._times = np.asarray(raw["curve_times"])
        self._logs = np.asarray(raw["curve_log_discounts"])

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float64, device=device)

        if (self._times.ndim != 1 or self._times.shape != self._logs.shape or
                not len(self._times) or self._times[0] != 0. or self._logs[0] != 0. or
                not np.isfinite([self._times,self._logs]).all() or np.any(np.diff(self._times)<=0)):
            raise ValueError("할인곡선의 시작은 t=0, log D=0이고 만기는 증가해야 합니다.")

        def vector(value, key, scalar=False):
            v = tensor(value)
            if scalar and v.ndim == 0:
                v = v.repeat(self.dim)
            if v.shape != (self.dim,) or not torch.isfinite(v).all():
                raise ValueError(f"{key}에는 자산별로 유효한 값 {self.dim}개가 필요합니다.")
            return v

        def cholesky(value):
            corr = tensor(value)
            if (corr.shape != (self.dim,self.dim) or not torch.isfinite(corr).all() or
                    not torch.allclose(corr, corr.T, atol=1e-12, rtol=0.) or
                    not torch.allclose(corr.diag(),torch.ones_like(corr.diag()),atol=1e-12,rtol=0.)):
                raise ValueError("상관행렬은 대칭이고 대각선이 1이어야 합니다.")
            try:
                return corr, torch.linalg.cholesky(corr)
            except torch.linalg.LinAlgError as exc:
                raise ValueError("상관행렬은 양의 정부호여야 합니다.") from exc

        self.fee = vector(raw.get("fee", FEE), "fee", scalar=True)
        # 공통 요율이면 기존 결과와 같은 연산 순서(거래대금 합산 후 곱셈)를 쓴다.
        self.uniform_fee = bool((self.fee == self.fee[0]).all())
        self._charge = self.fee[0] if self.uniform_fee else self.fee
        self.cap = vector(raw.get("cap", 48.), "cap", scalar=True)
        self.sigma = vector(raw["sigma"], "sigma")
        self.q = vector(raw["q"], "q")
        self.corr, self.factor = cholesky(raw["corr"])
        if ((self.fee < 0.).any() or (self.fee >= 1.).any() or (self.cap <= 0.).any()
                or (self.sigma <= 0.).any() or not 0 <= self.lam < float("inf") or
                not 0 < self.notional < float("inf") or
                (vector(self.issue_closes, "issue_closes") <= 0.).any()):
            raise ValueError("수수료는 [0,1), λ는 0 이상, 액면·변동성·가격·한도는 양수입니다.")
        self.device = self.sigma.device
        # 평가일과 다음 시장일의 간격이 주말·휴장에 따라 달라지므로 ACT/365를 쓴다.
        # 선도금리 = log(D_k / D_{k+1}) / Δt. 주가와 현금에 같은 곡선을 적용한다.
        self.discount = tensor([self.df_date(d) for d in self.dates])
        self.dt = tensor(np.diff([self.years(d) for d in self.dates]))
        self._growth = self.discount[:-1] / self.discount[1:]
        self.forwards = self._growth.log() / self.dt
        self._drift = (self.forwards[:, None] - self.q - .5*self.sigma.square()) * self.dt[:, None]
        self._diffusion = self.sigma * self.dt.sqrt()[:, None]
        self._dividend = torch.expm1(self.dt[:, None] * self.q)

        # 표준(시점 고정) 계산은 기존 논문 코드의 연산 순서를 유지한다.
        # 변동성·배당률·상관·가격 드리프트의 전망은 구간 시작일 기준 계단형이다.
        self.sigmas = self.sigma.expand(self.steps, -1).clone()
        self.qs = self.q.expand(self.steps, -1).clone()
        self._factors = None
        self.measure = "risk_neutral"
        self.forecast = deepcopy(raw.get("forecast", []))
        self._mu = None
        last = -1
        for row in self.forecast:
            k = self.dates.index(row["from_date"])
            if not last < k < self.steps or row["as_of"] > min(self.as_of,self.dates[k]):
                raise ValueError("전망 작성일 또는 적용 시작일을 확인하세요.")
            last = k
            if "sigma" in row:
                self.sigmas[k:] = vector(row["sigma"],"sigma")
            if "q" in row:
                self.qs[k:] = vector(row["q"],"q")
            if "corr" in row:
                if self._factors is None:
                    self._factors = self.factor.expand(self.steps,-1,-1).clone()
                self._factors[k:] = cholesky(row["corr"])[1]
            if "mu" in row:
                # mu는 총수익률이 아닌 배당락 주가의 연율 드리프트이므로 q를 또 빼지 않는다.
                if self._mu is None:
                    self._mu = torch.full_like(self.qs, float("nan"))
                self._mu[k:] = float("nan") if row["mu"] is None else vector(row["mu"],"mu")
        if self.forecast:
            if (self.sigmas <= 0).any():
                raise ValueError("전망 변동성은 양수여야 합니다.")
            mu = self.forwards[:,None] - self.qs
            if self._mu is not None:
                if torch.isfinite(self._mu[self.as_of_day:]).any():
                    self.measure = "physical"
                mu = torch.where(torch.isfinite(self._mu),self._mu,mu)
            self._drift = (mu - .5 * self.sigmas.square()) * self.dt[:,None]
            self._diffusion = self.sigmas * self.dt.sqrt()[:,None]
            self._dividend = torch.expm1(self.dt[:,None] * self.qs)
            self.sigma = self.sigmas[self.as_of_day]
            self.q = self.qs[self.as_of_day]
            if self._factors is not None:
                self.factor = self._factors[self.as_of_day]
                self.corr = self.factor @ self.factor.T

    def years(self, iso):
        return (date.fromisoformat(iso)-self.origin).days/365.

    def df_date(self, iso):
        t = self.years(iso)
        if not self._times[0] <= t <= self._times[-1]:
            raise ValueError("Date outside calibrated curve")
        return float(np.exp(np.interp(t, self._times, self._logs)))

    def path_segment(self, spot, normals, day):
        if day < self.as_of_day:
            raise ValueError("관측 시점보다 과거에서 시작하는 조건부 경로는 만들 수 없습니다.")
        if (normals.ndim != 3 or spot.ndim != 2 or day + normals.shape[1] > self.steps
                or normals.shape[::2] != spot.shape or spot.shape[-1] != self.dim):
            raise ValueError("시장 충격은 [경로 수, 기간, 자산 수], 현재가는 [경로 수, 자산 수]입니다.")
        end = day + normals.shape[1]
        # z[경로, 구간, 자산]은 독립 표준정규. 각 구간의 L을 곱해 상관을 부여한다.
        if self._factors is None:
            noise = normals.to(self.sigma) @ self.factor.T
        else:
            noise = torch.einsum("ntj,tij->nti", normals.to(self.sigma), self._factors[day:end])
        inc = self._drift[day:end] + noise * self._diffusion[day:end]
        return spot[:, None] * inc.cumsum(1).exp()

    def dividend(self, next_spot, day):
        # 연속 배당수익률을 종가 기준 등가 배당으로 환산한다.
        # 수량이 음수인 공매도 포지션은 같은 비율로 배당을 지급한다.
        return next_spot * self._dividend[day]


class Contract:
    def __init__(self, raw, issue, market):
        terms = raw["issues"][issue]
        self.issue, self.isin = issue, terms["isin"]
        self.terms = terms
        self.dim = market.dim
        self.notional = float(terms.get("notional",market.notional))
        self.ki_touch = terms.get("ki_comparison", "strict_below") == "at_or_below"
        self.ki_barrier = terms["ki_barrier"]
        self.ki = self.ki_barrier is not None
        self.reference_prices = tuple(terms["reference_prices"])
        self.reference_date = terms["reference_date"]
        initial_ratios = np.asarray(raw["issue_closes"])/np.asarray(self.reference_prices)
        self._factor = market.sigma.new_tensor(initial_ratios)
        has_observation = self.reference_date < market.dates[0]
        self.initial_low = float(initial_ratios.min()) if has_observation else float("inf")
        self.initial_low = min(self.initial_low, float(terms.get("initial_low", self.initial_low)))
        self.initial_hit = self.ki and bool(self.is_hit(self.initial_low))
        self.schedule = {market.dates.index(e["date"]): e for e in terms["schedule"]}
        self.call_days = tuple(self.schedule)[:-1]
        self.T = tuple(self.schedule)[-1]
        self.call_barriers = {d: self.schedule[d]["barrier"] for d in self.call_days}
        self.call_amounts = {d: self.schedule[d]["amount"] for d in self.call_days}
        self.lizard_barriers = {d: self.schedule[d]["lizard_barrier"] for d in self.call_days
                                if "lizard_barrier" in self.schedule[d]}
        self.lizard_amounts = {d: self.schedule[d]["lizard_amount"] for d in self.lizard_barriers}
        self.lizard_days = tuple(self.lizard_barriers)
        self.lizard = bool(self.lizard_days)
        # 기존 체크포인트의 리자드 특성 3칸을 보존하되, 약관이 더 길면 그만큼 늘린다.
        self.lz_dim = max(3, len(self.lizard_days))
        self.strike = self.schedule[self.T]["barrier"]
        self.maturity_amount = self.schedule[self.T]["amount"]
        self.pay_df = {d: market.df_date(e["payment_date"]) for d, e in self.schedule.items()}
        self.hedge_days = tuple(raw["hedge_days"][:self.T]) + (False,)
        self.monitor_assets = tuple(tuple(row) for row in raw["open_masks"][:self.T+1])
        if not has_observation:
            self.monitor_assets = ((False,) * self.dim,) + self.monitor_assets[1:]
        self.mask = torch.as_tensor(self.monitor_assets, device=market.device, dtype=torch.bool)
        self._lz_thresholds = market.sigma.new_tensor(
            [*self.lizard_barriers.values(), *([0.] * (self.lz_dim-len(self.lizard_days)))])
        early = [f"{kind}_{d}" for d in self.call_days for kind in
                 (("regular", "lizard") if d in self.lizard_barriers else ("regular",))]
        self.legs = tuple(early + ["put", "digital"])

    def is_hit(self, worst):
        """녹인 접촉 여부. 경계값에서 미만과 이하를 반드시 구분한다."""
        if not self.ki:
            return torch.zeros_like(worst,dtype=torch.bool) if torch.is_tensor(worst) else False
        return worst <= self.ki_barrier if self.ki_touch else worst < self.ki_barrier

    def ratios(self, spot):
        """거래가격은 발행일 100 기준이며 계약 성과는 약관상 최초기준가로 계산한다."""
        return (spot/FACE) * self._factor

    def initial_eligibility(self, rows):
        flags = [self.initial_low >= b for b in self.lizard_barriers.values()]
        flags.extend([False] * (self.lz_dim-len(flags)))
        return torch.tensor(flags, device=self.mask.device).expand(rows, self.lz_dim)

    def segment_states(self, path, start, hit, elig):
        """다음 평가일 종가까지 KI·리자드 상태를 계산한다. 각 자산의 개장일만 관측한다."""
        end = start + path.shape[1]
        ratios = self.ratios(path)
        worst = ratios[:, -1].amin(-1)
        if not self.ki and not self.lizard:
            return worst, hit[:, None].expand(-1, end-start), elig[:, None, :].expand(-1, end-start, -1)
        # 자산별 유효 종가로만 장벽을 관측한다. 휴장 자산을 최솟값에서 제외한다.
        local = ratios.masked_fill(~self.mask[start+1:end+1], float("inf")).amin(-1)
        low = torch.cummin(local, dim=1).values
        hits = (hit[:, None] | self.is_hit(low)) if self.ki else hit[:, None].expand_as(low)
        live_elig = elig[:, None, :] & (low[:, :, None] >= self._lz_thresholds)
        return worst, hits, live_elig

    def event(self, day, worst, hit, elig):
        """당일 종가를 KI·리자드 이력에 반영한 직후 상환 종류를 확정한다."""
        # KI형은 과거 터치와 만기 기준 미달이 동시에 필요하다.
        # 따라서 만기 기준 미달이어도 KI 미발생이면 약정 정상 지급액을 쓴다.
        if day == self.T:
            loss = worst < self.strike
            if self.ki:
                loss &= hit
            return torch.where(loss, MATURITY_LOSS, MATURITY_NORMAL)
        event = torch.zeros_like(worst, dtype=torch.long)
        if day in self.lizard_barriers:
            event = torch.where(elig[:, self.lizard_days.index(day)], LIZARD, event)
        # 정규·리자드 동시 충족 시 정규가 우선이다.
        return torch.where(worst >= self.call_barriers[day], REGULAR, event)

    def expire(self, elig, day):
        if day not in self.lizard_barriers:
            return elig
        keep = [i < len(self.lizard_days) and self.lizard_days[i] > day for i in range(self.lz_dim)]
        return elig & torch.tensor(keep, device=elig.device)

    def payout(self, day, worst, event, leg):
        """지급일 현금흐름. 채권은 정상 만기 지급액에 맞추고 상환 시점별 차이를 별도 기록한다."""
        ones = torch.ones_like(worst)
        maturity = self.maturity_amount
        bank = maturity * self.pay_df[self.T] / self.pay_df[day]
        if leg == "bank":
            return ones * bank
        if day == self.T:
            loss = event == MATURITY_LOSS
            if leg == "whole":
                return torch.where(loss, FACE*worst, maturity*ones)
            if leg == "put":
                return torch.where(loss, -FACE*(self.strike-worst), 0.)
            if leg == "digital":
                return torch.where(loss, ones*(FACE*self.strike-maturity), 0.)
            return torch.zeros_like(worst)
        amount = torch.where(event == LIZARD, ones*self.lizard_amounts.get(day, self.call_amounts[day]),
                             ones*self.call_amounts[day])
        if leg == "whole":
            return amount
        if leg == f"regular_{day}":
            return torch.where(event == REGULAR, amount-bank, 0.)
        if leg == f"lizard_{day}":
            return torch.where(event == LIZARD, amount-bank, 0.)
        return torch.zeros_like(worst)


def load(issue, device="cpu"):
    raw = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    raw.update(raw['markets'][str(issue)])
    market = Market(raw, device)
    return market, Contract(raw, str(issue), market)


def cash_after_trade(cash, spot, inventory, target, detach_fee=False, *, fee_rate=FEE):
    """주문 후 현금, 수수료, 거래대금. 수수료는 최초 진입과 청산 모두에 부과한다.

    target은 매매 수량이 아닌 거래 직후 총보유량이다. 매도 시 현금은 증가하지만
    비용은 매수·매도 양쪽에 발생하므로 거래량의 절댓값에 자산별 요율을 곱한다.
    detach_fee는 교정 후보의 수수료 좌우 미분을 따로 계산할 때에만 사용한다.
    """
    delta = target-inventory
    turnover = (spot*delta.abs()).sum(-1)
    if isinstance(fee_rate, (list, tuple, np.ndarray)):
        fee_rate = spot.new_tensor(fee_rate)
    fee = fee_rate * turnover if not getattr(fee_rate, "ndim", 0) else ((spot*delta.abs()) * fee_rate).sum(-1)
    return cash - (spot*delta).sum(-1) - (fee.detach() if detach_fee else fee), fee, turnover


def _shocks(market, contract, shocks, step):
    if shocks.ndim != 3 or shocks.shape[-1] != market.dim or len(shocks) == 0 or not market.as_of_day <= step < contract.T:
        raise ValueError("Expected nonempty asset-aligned shock bank and valid post-observation date")
    steps = shocks.shape[1]
    # Conditional banks are remaining-only, or an unsliced full master/contract bank.
    if steps in {market.steps, contract.T}:
        shocks = shocks[:, step:contract.T]
    elif steps == market.steps-step:
        shocks = shocks[:, :contract.T-step]
    if shocks.shape[1] != contract.T-step:
        raise ValueError("Shocks must cover remaining dates")
    return shocks.to(device=market.device, dtype=torch.float64)


def rollout(market, contract, policy, shocks, premium=0., leg="whole", *, step=0, spot=None,
            hit=None, elig=None, cash=None, inventory=None, sleeves=None, posttrade=False, on_trade=None):
    """발행 프리미엄과 거래비용을 포함한 한 정책의 경로별 손익이다.

    step > 0이면 오늘 평가를 마치고도 살아 있는 상태를 전달한다. 현재 주문이
    이미 체결되었다면 posttrade=True로 주어 같은 주문을 한 번 더 내지 않는다.
    """
    if leg not in ("bank", "whole", *contract.legs):
        raise ValueError(f"Unknown liability leg {leg}")
    if step and any(x is None for x in (spot, hit, elig, cash, inventory)):
        raise ValueError("Supply all live state for a conditional rollout")
    z = _shocks(market, contract, shocks, step)
    n = len(z)
    def state(value, shape, default):
        if value is None:
            return z.new_full(shape, default)
        if value.shape != shape:
            raise ValueError(f"Expected state of shape {shape}")
        return value.to(z)
    spot = state(spot, (n, market.dim), FACE)
    cash = state(cash, (n,), float(premium))
    inventory = state(inventory, (n, market.dim), 0.)
    if hit is None:
        hit = torch.full((n,), contract.initial_hit, dtype=torch.bool, device=z.device)
    if elig is None:
        elig = contract.initial_eligibility(n)
    if hit.dtype != torch.bool or elig.dtype != torch.bool or hit.shape != (n,) or elig.shape != (n, contract.lz_dim):
        raise ValueError("Invalid binary contract state")
    reset = torch.zeros_like(cash)
    fees, turnover = reset, reset
    max_holding = inventory.detach().abs().amax(-1)
    ids = torch.arange(n, device=z.device)
    result, returned = {}, []
    start = step
    for end in (*contract.call_days, contract.T):
        if end <= start:
            continue
        # 속도를 위해 다음 상환일까지 경로를 미리 생성하되 정책에는 현재 종가와
        # 현재까지 확정된 상태만 전달한다. 미래의 참조가격이나 실제 상환일은 전달하지 않는다.
        path = market.path_segment(spot, z[:, start-step:end-step], start)
        worst, hits, eligibility = contract.segment_states(path, start, hit, elig)
        for d in range(start, end):
            if contract.hedge_days[d] and not (posttrade and d == step):
                if policy is None:
                    target = torch.zeros_like(inventory)
                else:
                    target, sleeves = policy.act(d, spot, hit, elig, inventory, sleeves, cash=cash)
                    target = target.to(inventory)
                    if target.shape != inventory.shape:
                        raise ValueError("Target shape must match holdings")
                if on_trade is not None:
                    on_trade(d, ids, spot, hit, elig, inventory, target)
                cash, fee, traded = cash_after_trade(cash, spot, inventory, target, fee_rate=market._charge)
                inventory = target
                fees = fees + fee.detach()*market.discount[d]
                turnover = turnover + traded.detach()
                max_holding = torch.maximum(max_holding, inventory.detach().abs().amax(-1))
            idx = d-start
            spot = path[:, idx]
            cash = cash*market._growth[d] + (inventory*market.dividend(spot, d)).sum(-1)
            hit, elig = hits[:, idx], eligibility[:, idx]
        event = contract.event(end, worst, hit, elig)
        take = torch.nonzero(event, as_tuple=True)[0]
        if len(take):
            accounts, closing_fee, closing_volume = cash_after_trade(
                cash[take], spot[take], inventory[take], torch.zeros_like(inventory[take]), fee_rate=market._charge)
            payment = contract.payout(end, worst[take], event[take], leg)
            # 상환 평가일에는 포지션을 전량 청산하고 그 뒤 주문을 중단한다.
            # 청산금은 평가일, 고객 지급액은 실제 지급일을 기준으로 각각 할인한다.
            pv = accounts*market.discount[end] - payment*contract.pay_df[end]
            chunk = dict(terminal_pnl=pv/market.discount[contract.T], discounted_pnl=pv,
                         discounted_fees=fees[take]+closing_fee.detach()*market.discount[end],
                         turnover=turnover[take]+closing_volume.detach(), max_holding=max_holding[take],
                         redemption_day=torch.full_like(event[take], end), redemption_worst=worst[take],
                         payout=payment, ki_hit=hit[take], event_code=event[take])
            for k, v in chunk.items():
                result.setdefault(k, []).append(v)
            returned.append(ids[take])
        keep = torch.nonzero(event == 0, as_tuple=True)[0]
        if not len(keep):
            break
        ids, z, spot, hit, elig, cash, inventory, fees, turnover, max_holding = (
            x[keep] for x in (ids, z, spot, hit, elig, cash, inventory, fees, turnover, max_holding))
        elig = contract.expire(elig, end)
        if sleeves is not None:
            sleeves = sleeves[keep]
        start = end
    order = torch.cat(returned).argsort()
    return {k: torch.cat(v)[order] for k, v in result.items()}


def price_samples(market, contract, shocks):
    """고객에게 지급할 금액의 발행일 현재가치를 경로별로 구한다.

    수수료와 주식 거래는 없다. 전체 지급액은 채권과 각 구성항의 합과 같다.
    위험중립 발행 프리미엄은 pricing.price에서 독립 난수와 함께 산출한다.
    """
    z = _shocks(market, contract, shocks, 0)
    n = len(z)
    ids = torch.arange(n, device=z.device)
    spot = z.new_full((n, market.dim), FACE)
    hit = torch.full((n,), contract.initial_hit, dtype=torch.bool, device=z.device)
    elig = contract.initial_eligibility(n)
    out = {k: z.new_zeros(n) for k in ("whole", "bank", *contract.legs)}
    start = 0
    for end in (*contract.call_days, contract.T):
        path = market.path_segment(spot, z[:, start:end], start)
        worst, hits, eligibility = contract.segment_states(path, start, hit, elig)
        hit, elig = hits[:, -1], eligibility[:, -1]
        event = contract.event(end, worst, hit, elig)
        take = event != 0
        settled = ids[take]
        if len(settled):
            exit_worst, codes = worst[take], event[take]
            for leg in out:
                out[leg][settled] = contract.payout(end, exit_worst, codes, leg)*contract.pay_df[end]
        keep = torch.nonzero(~take, as_tuple=True)[0]
        if not len(keep):
            break
        ids, z, spot, hit, elig = (x[keep] for x in (ids, z, path[:, -1], hit, contract.expire(elig, end)))
        start = end
    return out
