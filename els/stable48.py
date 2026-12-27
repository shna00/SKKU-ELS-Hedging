"""재학습 없는 부모 추론. 파일명 48은 원 실험에서 사용했던 보유 한도를 뜻합니다.

각 시드가 제안한 구간의 양 끝을 단순 평균한 뒤, 실제 보유량을 딱 한 번 투영합니다.
시드마다 가상의 계정을 따로 가지고 있거나 여러 차례 거래하는 전략이 아닙니다.
새 계약에서는 market.cap에 자산별 수량 한도를 지정합니다.
"""
import torch
from . import models


class Parent(torch.nn.Module):
    family = "A"
    leg = "whole"
    sleeve_count = 0
    band = True

    def __init__(self, market, contract, ensemble):
        super().__init__()
        if not isinstance(ensemble, models.Ensemble) or not len(ensemble.nets):
            raise ValueError("A trained band ensemble is required")
        if (ensemble.dim, ensemble.lz_dim) != (market.dim, contract.lz_dim):
            raise ValueError("Parent and market/contract dimensions disagree")
        # 한도와 계산 장치는 훈련·주문·평가에서 동일해야 합니다.
        cap = torch.as_tensor(ensemble.cap, dtype=torch.float64, device=market.device)
        if not torch.all(cap == market.cap):
            raise ValueError("Ensemble and market position limits disagree")
        self.market, self.contract, self.ensemble = market, contract, ensemble
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        return self.ensemble(x)

    @torch.no_grad()
    def bounds(self, day, spot, ki, elig):
        """이번 종가의 KI·리자드 판정까지 끝난 생존 상품의 자산별 [하한, 상한]입니다."""
        if not self.market.as_of_day <= day < self.contract.T:
            raise ValueError("Use only information available by the current trading date")
        x = models.features(self.market, self.contract, slice(day, day+1), spot[:,None],
                            ki[:,None], elig[:,None])
        return self(x.to(next(self.parameters()).dtype)).chunk(2, -1)

    def act(self, day, spot, ki, elig, inventory, sleeves=None, *, cash=None):
        if sleeves is not None:
            raise ValueError("A band ensemble trades one common inventory")
        lo, hi = self.bounds(day, spot, ki, elig)
        # 정확히 경계에 닿으면 보유량과 보유량에 대한 미분값을 그대로 유지합니다.
        return torch.where(inventory < lo, lo, torch.where(inventory > hi, hi, inventory)), None


class Inner(Parent):
    """후보별 내부 롤아웃에 쓰는 부모입니다.

    마지막 묶음을 같은 크기로 채우면 묶음 분할에 따른 행렬 곱 반올림 차이를
    줄일 수 있습니다. 채운 가상 행은 반환 직전에 버리고 실제 평가에 넣지 않습니다.
    """
    def __init__(self, source):
        super().__init__(source.market, source.contract, source.ensemble)

    @torch.no_grad()
    def forward(self, x):
        n = 32768 if x.is_cuda else 128
        out = []
        for chunk in x.split(n):
            padded = torch.nn.functional.pad(chunk, (0,0,0,n-len(chunk))) if len(chunk)!=n else chunk
            out.append(super().forward(padded)[:len(chunk)].clone())
        return torch.cat(out)
