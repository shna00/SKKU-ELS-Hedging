"""한 계약을 발행부터 마지막 지급까지 관리하는 교육용 주문·원장 API.

recommend에는 해당 날짜에 실제 알 수 있는 가격과 전망만 넣습니다.
거래 제안은 장부에 즉시 반영되지 않습니다. 실제 체결을 받아야 다음 날로 넘어갑니다.
"""
import hashlib
import json
import math
from copy import deepcopy

import torch

from . import config, reference
from .stable48 import Parent
from .correction import WeightedPolicy
from .metrics import read, save_json

EVENTS = ("live", "regular", "lizard", "maturity_normal", "maturity_loss")


def _digest(data):
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


class Hedger:
    """금액은 액면 100당, 수량은 발행일 100으로 정규화한 기초자산 단위입니다.

    외부 입력 closes와 fill_prices는 원시 가격을 사용합니다.
    예시: 주문을 받아보려면 recommend, 체결·미체결을 반영하려면 record_execution,
    모의실험에서만 제안대로 전량 체결하려면 accept_simulated를 호출합니다.
    """

    @classmethod
    def representative(cls, issue, device="cpu", **options):
        return cls(*reference.load(issue, device), **options)

    @classmethod
    def trained(cls, spec, directory, device="cpu", **options):
        from .training import load
        from pathlib import Path
        m, c = config.load(spec, device=device)
        net, u, gate = load(m, c, directory)
        premium = read(Path(directory)/"training.json")["premium"]
        return cls(m, c, net, premium, u, gate, **options)

    def __init__(self, market, contract, ensemble, premium, u, gate, *,
                 strategy="weighted", inner_paths=8192, query_batch=2, scenario_chunk=2048, seed=42):
        if strategy not in ("weighted", "ens", "none") or market.as_of_day != 0:
            raise ValueError("발행일 기준 시장과 지원하는 전략을 선택하세요.")
        if not 0 <= premium < math.inf:
            raise ValueError("초기 프리미엄이 유효하지 않습니다.")
        self.m, self.c, self.net = market, contract, ensemble
        self.strategy = strategy
        self.options = dict(inner_paths=inner_paths, query_batch=query_batch, seed=seed,
                            scenario_chunk=scenario_chunk, u=u, gate_u=gate)
        model = hashlib.sha256()
        if strategy != "none" and ensemble is None:
            raise ValueError("이 전략에는 동결된 앙상블이 필요합니다.")
        for name, x in (ensemble.state_dict().items() if ensemble is not None else ()):
            model.update(name.encode())
            model.update(x.detach().cpu().contiguous().numpy().tobytes())
        self.identity = _digest([market.snapshot, contract.terms, premium, self.options,
                                 strategy, model.hexdigest()])
        self.day = -1
        self.h = torch.zeros_like(market.sigma)[None]
        self.cash = self.h.new_tensor([premium])
        self.hit = torch.tensor([contract.initial_hit], device=market.device)
        self.elig = contract.initial_eligibility(1)
        self.pending = None
        self.history = []
        self.redemption = None
        self.settled = False
        self._bind()

    def _bind(self):
        if self.strategy == "none" and self.net is None:
            self.parent = self.policy = None
            return
        self.parent = Parent(self.m, self.c, self.net)
        self.policy = (WeightedPolicy(self.m, self.c, self.parent, **self.options)
                       if self.strategy == "weighted" else self.parent)

    @property
    def next_date(self):
        return None if self.redemption else self.m.dates[self.day+1]

    def _vector(self, xs, positive=False):
        x = self.h.new_tensor(xs)
        if x.shape != (self.m.dim,) or not torch.isfinite(x).all() or (positive and (x<=0).any()):
            raise ValueError("자산 순서·수량·가격이 올바르지 않습니다.")
        return x[None]

    @torch.no_grad()
    def recommend(self, date, closes, *, update=None):
        """거래가 없는 날도 호출합니다. 당일 상환이 확정되면 추가 헤지 대신 전량 청산합니다."""
        if self.pending is not None or self.redemption or date != self.next_date:
            raise ValueError("직전 주문 확정 여부, 상환 여부와 다음 관측일을 확인하세요.")
        m, c, t = self.m, self.c, self.day+1
        close = self._vector(closes, True)
        base = self._vector(m.issue_closes, True)
        if not t and not torch.equal(close, base):
            raise ValueError("첫 종가는 발행일 시장 입력과 같아야 합니다.")
        s = close / base * 100
        cash, hit, elig = self.cash, self.hit, self.elig
        w = c.ratios(s).amin(-1)
        # 어제~오늘의 이자·배당은 어제 확정한 시장으로 먼저 결산합니다.
        if t:
            cash = cash*m._growth[t-1] + (self.h*m.dividend(s, t-1)).sum(-1)
            w, hits, flags = c.segment_states(s[:, None], t-1, hit, elig)
            hit, elig = hits[:, 0], flags[:, 0]
        if update is not None:
            m, c = config.refresh(m, c, t, update)
        event = c.event(t, w, hit, elig) if t in c.schedule else None
        code = int(event.item()) if event is not None else 0
        payout = None
        if code:
            y = torch.zeros_like(self.h)
            payout = float(c.payout(t, w, event, "whole")[0])
            action = "liquidate"
        else:
            elig = c.expire(elig, t)
            y, action = self.h, "no_trade_day"
            if c.hedge_days[t]:
                if self.strategy == "none":
                    y, action = torch.zeros_like(self.h), "none"
                else:
                    policy=self.policy
                    if update is not None:
                        # 주문 계산이 실패해도 직전 정상 장부와 모수는 그대로 둡니다.
                        parent=Parent(m,c,self.net)
                        policy=(WeightedPolicy(m,c,parent,**self.options)
                                if self.strategy=="weighted" else parent)
                    y, _ = policy.act(t, s, hit, elig, self.h, cash=cash)
                    action = ("parent" if self.strategy == "ens" else
                              policy.last_diagnostic["labels"][0])
        if update is not None and self.m is not m:
            self.m, self.c = m, c
            self._bind()
        delta = y-self.h
        row = dict(date=date, assets=list(m.assets), closes=close[0].tolist(),
                   worst=float(w[0]), ki=bool(hit[0]), eligible=elig[0,:len(c.lizard_days)].tolist(),
                   event=EVENTS[code], action=action, cash_before=float(cash[0]),
                   inventory=self.h[0].tolist(), target=y[0].tolist(), order=delta[0].tolist(),
                   raw_units=(delta*m.notional/base)[0].tolist(),
                   estimated_fee=float((delta.abs()*s*m.fee).sum()),
                   payout=payout, payment_date=c.schedule[t]["payment_date"] if code else None,
                   update=deepcopy(update))
        self.pending = (row, cash, hit, elig, y)
        return deepcopy(row)

    def record_execution(self, signed_quantity, *, fill_prices=None, fee=None):
        """signed_quantity는 정규화 체결 수량(order 기준)입니다.
        매수 +, 매도 −, 미체결은 0 벡터, 수수료는 액면 100당 총액입니다.
        실제 체결 수량 × 자산별 발행 종가 / 계약 액면으로 변환한 뒤 넣습니다."""
        if self.pending is None:
            raise ValueError("미확정 제안이 없습니다.")
        row, before, hit, elig, y = self.pending
        t = self.day+1
        m = self.m
        dq = self._vector(signed_quantity)
        asked = y-self.h
        if ((dq*asked < 0).any() or (dq.abs()>asked.abs()+1e-12).any()
            or ((self.h+dq).abs()>m.cap+1e-10).any()):
            raise ValueError("체결 방향·한도 또는 요청 수량을 확인하세요.")
        h = torch.where(dq == asked, y, self.h+dq)
        if row["payout"] is not None and (h != 0).any():
            raise ValueError("상환일의 전량 청산을 확인한 후 마감하세요.")
        raw = self._vector(row["closes"] if fill_prices is None else fill_prices, True)
        fill = raw / self._vector(m.issue_closes, True)*100
        cost = float((dq.abs()*fill*m.fee).sum()) if fee is None else float(fee)
        if not 0 <= cost < math.inf:
            raise ValueError("체결 비용을 확인하세요.")
        cash = before - (dq*fill).sum(-1) - cost
        if not torch.isfinite(cash).all():
            raise ArithmeticError("계정 잔액이 유한하지 않습니다.")
        row.update(filled=dq[0].tolist(), fill_prices=raw[0].tolist(), fee=cost,
                   cash_after=float(cash[0]), holdings=h[0].tolist())
        if row["payout"] is not None:
            # 청산은 평가일에 한다. 확정 부채는 별도 지급일 할인계수로 한 번만 차감한다.
            df = self.c.pay_df[t]
            row["discounted_pnl"] = float(cash[0]*m.discount[t]-row["payout"]*df)
            row["payment_day_balance"] = row["discounted_pnl"]/df
            self.redemption = deepcopy(row)
        self.day, self.cash, self.hit, self.elig, self.h = t, cash, hit, elig, h
        self.history.append(row)
        self.pending = None
        return deepcopy(row)

    def accept_simulated(self):
        """교육용 가정입니다. 오늘 종가로 전량 체결하며 브로커에 주문을 보내지 않습니다."""
        if self.pending is None:
            raise ValueError("미확정 제안이 없습니다.")
        return self.record_execution(self.pending[0]["order"])

    def settle(self, date):
        """고객 지급 당일 정산을 확인합니다. 이미 인식한 상환금을 이중 차감하지 않습니다."""
        if not self.redemption or self.settled or date != self.redemption["payment_date"]:
            raise ValueError("상환 확정 여부·지급일·중복 처리를 확인하세요.")
        self.settled = True
        self.cash = self.cash.new_tensor([self.redemption["payment_day_balance"]])
        return float(self.cash[0])

    def save(self, path):
        if self.pending is not None:
            raise ValueError("체결 확정 뒤에 저장하세요.")
        data = dict(identity=self.identity, history=self.history, settled=self.settled)
        save_json(path, dict(data=data, sha256=_digest(data)))

    def restore(self, path):
        """동일한 시장과 동결 모델에서 마지막 확정 상태를 복원합니다. 과거 주문을 다시 내지 않습니다."""
        snapshot = read(path)
        data = snapshot["data"]
        if (self.day != -1 or self.pending or data["identity"] != self.identity or
                snapshot["sha256"] != _digest(data)):
            raise ValueError("새 계정에서 계약·학습 가중치·전략과 저장 원장을 확인하세요.")
        for t, row in enumerate(data["history"]):
            if self.redemption or row["date"] != self.next_date:
                raise ValueError("관측일 또는 상환 기록 오류")
            if row["update"] is not None:
                self.m, self.c = config.refresh(self.m, self.c, t, row["update"])
            self.day = t
            self.h = self._vector(row["holdings"])
            self.hit = torch.tensor([row["ki"]], device=self.h.device)
            self.cash = self.h.new_tensor([row["cash_after"]])
            flags = row["eligible"]
            self.elig = torch.tensor([flags+[False]*(self.c.lz_dim-len(flags))],
                                     device=self.h.device, dtype=torch.bool)
            if row["payout"] is not None:
                self.redemption = deepcopy(row)
            self.history.append(row)
        if data["settled"]:
            self.settle(self.redemption["payment_date"])
        self._bind()
        return self

