"""Hard Weighted BGDH. 현재 관측을 반영해 주문 하나를 제안합니다.

1. 동결한 부모의 주문을 계산합니다.
2. 표본 A에서 현재 수량 유지·부모·새 후보의 발행일 환산 손익을 비교합니다.
3. 개선 후보가 하나라도 있으면 최종 후보 하나만 독립 표본 B로 검사합니다.
4. 검사를 통과하면 그 수량을, 그렇지 않으면 원래 부모의 수량을 반환합니다.

체결과 현금 갱신은 이 클래스 외부의 원장이 담당합니다. 이 함수는 실제 미래 가격이나
최종 상환 결과를 입력받지 않습니다. 거래 가능 종가에 상태를 관측한 직후 체결하는 모형입니다.
"""
from collections import Counter
import math

import torch

from .dual_policy import GATE_KEYS, OUTCOMES, _guard, _screen, _JointWalk
from .mse_stage2 import solve
from .stage2 import ConditionalOracle, Search, dated_bank
from .newbank import Tape
from .stable48 import Inner


class _CachedWalk(_JointWalk):
    def __init__(self, owner, step, spot, ki, elig, inventory, cash, bank, tape=None, rows=None):
        super().__init__(owner, step, spot, ki, elig, inventory, cash, bank)
        self.tape=Tape(owner,step,spot,ki,elig,inventory,cash,bank) if tape is None else tape
        self.rows=rows

    def subset(self, rows):
        return type(self)(self.owner,self.step,self.spot[rows],self.ki[rows],self.elig[rows],
                          self.anchor[rows],self.cash[rows],self.bank,self.tape,rows)

    def _priced(self,target,derivative):
        return self.tape.samples(target,derivative,rows=self.rows)


class WeightedPolicy:
    """부모의 목표 보유량을 현금·거래비용·만기 지급까지 반영해 교정합니다.

    u는 기울기 및 탐색용 임계값이고 gate_u는 독립적으로 보정한 검사 임계값입니다.
    두 값 모두 발행일 현재가치 손실의 99% 분위수입니다. inner_paths는 내부 경로
    수(M), query_batch는 동시에 처리할 외부 상태 수(Q), scenario_chunk는 한 번에
    펼치는 내부 경로 수(C)입니다. C를 줄여도 남은 경로를 차례로 계산해 M을 지킵니다.

    accelerated=False로 설정하면 자동미분과 현금 원장을 사용하는 기준 구현으로
    비교할 수 있습니다. 기준 구현은 검증을 목적으로 하며 장기물에서는 느립니다.
    """
    family = "A"
    sleeve_count = 0
    method = "ordinary"
    lamb = 1.15

    def __init__(self, market, contract, parent, *, u, gate_u, query_batch=2,
                 scenario_chunk=2048, inner_paths=8192, phase="simulation",
                 progress=None, record_candidates=False, seed=42, accelerated=True):
        if (getattr(parent, "family", None) != "A" or getattr(parent, "leg", None) != "whole"
            or parent.contract.issue != contract.issue or market.device != next(parent.parameters()).device
            or not math.isfinite(u) or not math.isfinite(gate_u) or not phase
            or min(query_batch, scenario_chunk) < 1 or inner_paths < 4 or inner_paths % 2):
            raise ValueError("Incompatible joint parent, market, threshold or sampling parameters")
        if parent.market is not market or parent.contract is not contract:
            raise ValueError("Rebuild Parent with the current market and contract before correction")
        if any(isinstance(n, bool) or not isinstance(n, int)
               for n in (inner_paths, query_batch, scenario_chunk)):
            raise ValueError("Batch dimensions must be integers")
        self.cap = market.cap
        self.lamb = float(market.lam)
        self.accelerated = accelerated
        self.market = self.asof = market
        self.contract = contract
        self.parent = parent.eval().requires_grad_(False)
        self.inner_parent = Inner(self.parent)
        self.spec = Search()
        self.u, self.gate_u = float(u), float(gate_u)
        self.inner_paths, self.query_batch, self.scenario_chunk = inner_paths, query_batch, scenario_chunk
        self.phase, self.seed = phase, seed
        self.progress, self.record_candidates = progress, record_candidates
        self._initial = None
        self._judge = None
        self.reductions = 0
        self.last_diagnostic = {}
        self.gate_counts = Counter(dict.fromkeys(GATE_KEYS, 0))
        self.decision_counts = Counter(hold=0, parent=0, proposal=0)

    def set_asof(self, market):
        """만기 환산 기준을 유지하며 미래 경로 생성기만 바꾸던 연구 코드의 호환 함수입니다.

        금리·배당·계약·비용을 포함하는 전체 갱신에는 config.refresh를 사용하고
        새 시장과 계약에 Parent와 WeightedPolicy를 다시 연결하세요. 이때 실제 과거
        체결, 보유량, 현금, 관측 상태는 다시 계산하거나 초기화하지 않습니다.
        """
        if (market.dates != self.market.dates or market.device != self.market.device
                or market.assets != self.market.assets or market.lam != self.lamb or
                any(not torch.equal(getattr(market, k), getattr(self.market, k))
                    for k in ("discount", "_growth", "_dividend", "cap", "fee"))):
            raise ValueError("As-of GBM must retain the issuance treasury and calendar")
        self.asof = market
        self._initial = None

    def bank(self, step, device):
        return dated_bank(self.seed, self.phase+"/A", step, self.inner_paths, device, self.contract.T, self.market.dim)

    def guard_bank(self, step, device):
        if self._judge is None or self._judge[0] != step:
            self._judge = (step, dated_bank(self.seed, self.phase+"/B", step,
                                           self.inner_paths, device, self.contract.T, self.market.dim))
        return self._judge[1]

    def _solve(self, step, state, parent, bank):
        oracle = (_CachedWalk if self.accelerated else _JointWalk)(self, step, *state, bank)
        _, diag = solve(oracle, parent)
        tolerance = self.spec.minimum_gain
        finalist, index, counts = _screen(oracle.trials, "weighted", self.lamb, tolerance)
        checked = index.nonzero(as_tuple=True)[0]
        chosen = parent.clone()
        trace = {}
        if self.accelerated:
            del oracle.tape
        if len(checked) and not self.accelerated:
            doubled = [x[checked].repeat((2,) + (1,) * (x.ndim - 1)) for x in state]
            judge = ConditionalOracle(self, step, *doubled, self.guard_bank(step, parent.device))
            targets = torch.cat((parent[checked], finalist[checked]))
            loss = -judge.samples(targets, False) * self.market.discount[self.contract.T]
        if len(checked) and self.accelerated:
            judge = Tape(self, step, *(x[checked] for x in state), self.guard_bank(step, parent.device))
            loss = -torch.cat([judge.samples(q[checked],False) for q in (parent,finalist)]) * self.market.discount[self.contract.T]
            del judge
        if len(checked):
            accept, status = _guard(*loss.chunk(2), self.gate_u, "weighted", self.lamb,
                                    tolerance, trace if self.record_candidates else None)
            counts.update(status)
            chosen[checked] = torch.where(accept[:, None], finalist[checked], parent[checked])
            accepted_hold = accept & (finalist[checked] == oracle.anchor[checked]).all(1)
            counts["accepted_hold"] = accepted_hold.sum()
            counts["accepted_proposal"] = accept.sum() - counts["accepted_hold"]
            diag["value_calls"] += 2
        numbers = dict(zip(counts, torch.stack(list(counts.values())).tolist()))
        numbers.update(decisions=len(parent), screened=len(checked), screen_none=len(parent)-len(checked))
        diag["gate_counts"] = dict.fromkeys(GATE_KEYS, 0) | numbers
        if sum(diag["gate_counts"][k] for k in OUTCOMES) != len(checked):
            raise ArithmeticError("Independent checks do not reconcile")
        # 탐색 점수는 u 기준입니다. 후보 간 A 비교와 독립 B 판정은 gate_u를 씁니다.
        # solve의 진단 변수명은 기존 실험과 호환되도록 이 지점에서 변경합니다.
        for label in ("hold", "parent", "selected"):
            diag["search_" + label + "_joint"] = diag.pop(label + "_mse")
        for key in ("minimum_parent_gain", "minimum_hold_gain"):
            diag["search_" + key] = diag.pop(key)
        if self.record_candidates:
            for row in diag["candidates"]:
                row["joint"] = row.pop("mse")
            diag.update(guard=trace, checked_rows=checked.tolist(),
                        visited_targets=[trial[0].tolist() for trial in oracle.trials])
        hold = (chosen == oracle.anchor).all(1)
        par = ~hold & (chosen == parent).all(1)
        names = ("hold", "parent", "proposal")
        labels = [names[i] for i in torch.where(hold, 0, torch.where(par, 1, 2)).tolist()]
        diag.update(parent_target=parent.tolist(), screen_target=finalist.tolist(),
                    selected_target=chosen.tolist(), labels=labels)
        return chosen, diag

    def _report(self, step, start, query_rows, diag, multiplicity=1):
        gates = {k: v*multiplicity for k, v in diag["gate_counts"].items()}
        self.gate_counts.update(gates)
        counts = {k: diag["labels"].count(k)*multiplicity for k in ("hold", "parent", "proposal")}
        self.decision_counts.update(counts)
        self.last_diagnostic = diag
        if self.progress:
            self.progress(dict(step=step, phase=self.phase, mode="joint_weighted", method=self.method,
                               query_start=start, query_rows=query_rows, gate_counts=gates,
                               value_calls=diag["value_calls"] if query_rows else 0,
                               gradient_calls=diag["gradient_calls"] if query_rows else 0,
                               inner_paths=self.inner_paths, scenario_chunk=self.scenario_chunk,
                               **{"selected_" + k: v for k, v in counts.items()}))

    @torch.no_grad()
    def act(self, day, spot, ki, elig, inventory, sleeves=None, *, cash=None):
        """거래일의 현재 상태에서 목표 수량과 빈 보조계정(None)을 반환합니다.

        spot, inventory는 (경로 수, 자산 수), ki, cash는 (경로 수,),
        elig는 (경로 수, 리자드 상태 수)입니다. 리자드가 없더라도 계약에서
        c.initial_eligibility로 초기화하세요. 조기상환이 확정되면 호출하지 않습니다.
        """
        c = self.contract
        if (sleeves is not None or cash is None
            or not max(self.market.as_of_day, self.asof.as_of_day) <= day < c.T
            or not c.hedge_days[day]
            or not len(spot) or spot.shape != (len(spot), self.market.dim) or inventory.shape != spot.shape
            or ki.shape != spot.shape[:1] or elig.shape != (len(spot), c.lz_dim) or cash.shape != ki.shape
            or any(x.device != self.market.device for x in (spot, inventory, ki, cash, elig))
            or ki.dtype != torch.bool or elig.dtype != torch.bool
            or any(x.dtype != torch.float64 or not torch.isfinite(x).all() for x in (cash, spot, inventory))
            or not (spot > 0).all() or (inventory.abs() > self.cap).any()):
            raise ValueError("Invalid same-close funded state or non-trading date")
        if day in c.call_days and c.event(day, c.ratios(spot).amin(-1), ki, elig).any():
            raise ValueError("Redeemed contracts must liquidate, never place a new order")
        self._judge = None
        state = (spot, ki, elig, inventory, cash)
        # 발행 시점의 동일한 상태끼리는 주문을 한 번만 구합니다. 이미 경로가
        # 갈라진 경우에는 각 경로의 관측값으로 별도 후보를 찾습니다.
        shared = day == 0 and all(torch.equal(x, x[:1].expand_as(x)) for x in state)
        if shared and self._initial is not None:
            old, target, diag = self._initial
            if all(torch.equal(x[:1], prev) for x, prev in zip(state, old)):
                self._report(day, 0, 0, diag, len(spot))
                return target.expand_as(spot).clone(), None
        extent = 1 if shared else len(spot)
        parent = self.parent.act(day, spot[:extent], ki[:extent], elig[:extent],
                                 inventory[:extent], cash=cash[:extent])[0]
        bank = self.bank(day, spot.device)
        targets = []
        for start in range(0, extent, self.query_batch):
            rows = slice(start, min(start + self.query_batch, extent))
            y, diag = self._solve(day, tuple(x[rows] for x in state), parent[rows], bank)
            if not torch.isfinite(y).all() or (y.abs() > self.cap).any():
                raise ArithmeticError("Selected trade outside joint feasible region")
            self._report(day, start, len(y), diag, len(spot) if shared else 1)
            targets.append(y)
        result = torch.cat(targets)
        self._judge = None
        if shared:
            self._initial = ([x[:1].clone() for x in state], result.clone(), self.last_diagnostic)
            result = result.expand_as(spot).clone()
        return result, None
