"""현재 주문에 대한 발행일 현재가치 손실과 자산별 방향미분입니다.

부모의 잔여 헤지, 이자, 배당, 매매 수수료, 최종 지급까지 모두 반영합니다.
후보를 비교할 때에는 부모의 독립 표본에서 정한 임계값을 고정합니다.
"""
import torch
from .stage2 import ConditionalOracle


def aggregate(values, method):
    if method != "ordinary":
        raise ValueError("Only ordinary Weighted BGDH is enabled")
    return values.mean(dim=1)


MSE_TARGET = 7.9
CVAR_TARGET = 3.49


def joint_score(pnl, lamb, u):
    """MSE/7.9 + λ·(u + 100·E[(손실-u)⁺])/3.49 를 외부 상태별로 계산합니다.

    손실은 할인 손익의 음수입니다. 임계값 u가 고정된 대리목적이며 매 후보마다
    손실을 정렬해 구하는 조건부 CVaR와는 구분합니다.
    """
    mse = pnl.square().mean(dim=1)
    expected_excess = torch.relu(-pnl - u).mean(dim=1)
    return mse / MSE_TARGET + (lamb / CVAR_TARGET) * (u + 100. * expected_excess)


class JointOracle(ConditionalOracle):
    def objective(self, target):
        self.value_calls += 1
        pnl = self.samples(target, False) * self.owner.market.discount[self.owner.contract.T]
        value = joint_score(pnl, self.owner.lamb, self.owner.u)
        if not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite funded joint loss")
        return value

    def differential(self, target):
        self.gradient_calls += 1
        terminal, cash, risky, _ = self.samples(target, True)
        discount = self.owner.market.discount[self.owner.contract.T]
        pnl = terminal * discount
        # 임계값과 일치하는 표본에서는 양의 부분 함수의 부분미분을 0으로 둡니다.
        # cash는 현금 1단위의 민감도, risky는 거래금액 1단위의 자산 민감도입니다.
        # funded는 동일 금액의 매입 대금이 현금에서 빠지는 효과를 차감합니다.
        fee = self.owner.market.fee
        slope = 2. * pnl / MSE_TARGET - (100. * self.owner.lamb / CVAR_TARGET) * (-pnl > self.owner.u)
        cash = (cash * discount).unsqueeze(-1)
        funded = risky * discount - cash
        # 매수는 비용이 늘고 매도 방향에서 매매금액을 늘리면 매도액이 줄어듭니다.
        # 두 방향의 평균과 반차를 각각 선형항과 절댓값 항으로 돌려줍니다.
        plus = aggregate(slope.unsqueeze(-1) * (funded - fee * cash), self.owner.method)
        minus = aggregate(slope.unsqueeze(-1) * (funded + fee * cash), self.owner.method)
        gradient = (plus + minus) / 2.
        fee_score = (plus - minus) / 2.
        # 보폭의 초기 크기만 MSE 곡률로 정합니다. 보폭을 줄이고 후보의 채택을
        # 판단할 때에는 위의 전체 목적함수를 다시 평가합니다.
        envelope = funded.abs() + fee * cash.abs()
        metric = (2. / MSE_TARGET * envelope.square().sum(-1).mean(1)).clamp_min(1.e-12)
        value = joint_score(pnl, self.owner.lamb, self.owner.u)
        if not all(torch.isfinite(v).all() for v in (value, gradient, fee_score, metric)):
            raise FloatingPointError("Nonfinite joint differential or score")
        return value, gradient, fee_score, metric.unsqueeze(1)
