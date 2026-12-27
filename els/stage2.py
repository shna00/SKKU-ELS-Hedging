"""현재 주문을 바꾸고 미래에는 동결한 부모를 따를 때의 조건부 표본 손익.

빠른 경로의 올바름을 검증하기 위해 실제 현금 원장과 PyTorch 역전파를 쓰는
기준 계산도 제공합니다. 현금과 주식 민감도는 모두 만기 단위로 반환합니다.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from . import engine


@dataclass(frozen=True)
class Search:
    """후보 탐색 반복 수, 보폭 축소 횟수, 채택에 필요한 최소 개선량입니다."""
    iterations: int = 2
    backtracks: int = 2
    minimum_gain: float = 1e-9


def _log01(r2):
    """난수 재현을 위해 frexp와 atanh 급수로 자연로그를 계산합니다.

    원 코드의 자체 로그 계산을 유지하여 운영체제별 libm의 미세한 차이를 피합니다.
    지수 분리 후 급수 입력의 절댓값은 0.172보다 작습니다.
    """
    mantissa, exp = np.frexp(r2)
    small = mantissa < .7071067811865476
    mantissa[small] *= 2.
    exp[small] -= 1
    u = (mantissa - 1.) / (mantissa + 1.)
    uu = u * u
    poly = np.full_like(u, 1./25.)
    for i in range(23, 0, -2):
        poly *= uu
        poly += 1./i
    return exp.astype(np.float64) * .6931471805599453 + (u + u) * poly


def dated_bank(seed, phase, step, rows, device, T, dim=3):
    """날짜별 조건부 표준정규 난수. 결과 모양은 (내부 경로, 잔여 일수, 자산 수).

    같은 날짜의 후보들은 동일한 난수를 공유합니다. A와 B는 phase가 달라 독립적으로
    생성됩니다. 바로 이웃한 두 경로에 Z와 -Z를 대입하므로 경로 수는 짝수입니다.
    장치나 물리적 묶음 크기가 변해도 기존 3자산 실험의 난수열을 재현합니다.
    """
    if not 0 <= step < T or rows < 4 or rows % 2 or dim < 1:
        raise ValueError("Invalid conditional scenario dimensions")
    # 아래 문자열은 기존 실험의 난수 식별자입니다. 실제 거래비용은 market.fee를 따릅니다.
    key = f"els3y-3bp-weighted-v1|{seed}|{phase}|{step}".encode()
    generator = np.random.PCG64(int.from_bytes(sha256(key).digest()[:16], "big"))
    size = (rows // 2) * dim * (T - step)
    values = np.empty(size, dtype=np.float64)
    start = 0
    while start < size:
        pairs = min(131072, max(16, (size - start) * 2 // 3))
        xy = (generator.random_raw((pairs, 2)) >> 11).astype(np.float64) * (2.**-52) - 1.
        r2 = xy[:, 0]**2 + xy[:, 1]**2
        valid = (0. < r2) & (r2 < 1.)
        r2 = r2[valid]
        z = (xy[valid] * np.sqrt(-2. * _log01(r2) / r2)[:, None]).ravel()
        n = min(size - start, len(z))
        values[start:start+n] = z[:n]
        start += n
    half = torch.from_numpy(values.reshape(T-step, rows//2, dim)).transpose(0,1).to(device)
    return torch.stack((half, -half), dim=1).reshape(rows, T-step, dim)


class ConditionalOracle:
    """종가 관측 뒤, 금일 거래 직전의 상태에 조건부인 손익 계산기입니다.

    이 모듈에서 anchor는 오늘 주문 전 보유량입니다. 최소분산 앵커 네트워크의
    출력과는 다릅니다. target은 매매수량이 아닌 거래 직후 보유량입니다.
    """
    def __init__(self, owner, step, spot, ki, elig, inventory, cash, bank):
        self.owner, self.step, self.spot = owner, step, spot
        self.ki, self.elig, self.anchor, self.cash = ki, elig, inventory, cash
        self.bank = bank
        self.value_calls = self.gradient_calls = 0

    def normalized_order(self, target):
        return (target - self.anchor) * self.spot

    def _sample_chunk(self, target, normals, derivative):
        owner = self.owner
        queries, width = len(self.spot), len(normals)
        def expand(x):
            return x.repeat_interleave(width, dim=0)
        spot = expand(self.spot)
        with torch.set_grad_enabled(derivative):
            leaf = expand(target).detach().requires_grad_(derivative)
            # 현금에서 금일 수수료를 차감하지만 미분은 보류합니다. 금일 절댓값 비용은
            # 주문의 매수·매도 방향에 따라 다르므로 joint_stage2에서 한 번만 다룹니다.
            # 미래 거래와 최종 청산의 수수료는 원장 안에서 미분합니다.
            cash_after, _, _ = engine.cash_after_trade(expand(self.cash), spot,
                                                        expand(self.anchor), leaf, detach_fee=True,
                                                        fee_rate=owner.market._charge)
            inventory = leaf.clone()
            shocks = normals.repeat(queries, 1, 1)
            result = engine.rollout(owner.asof, owner.contract, getattr(owner,"inner_parent",owner.parent), shocks,
                                    step=self.step, spot=spot, hit=expand(self.ki),
                                    elig=expand(self.elig), cash=cash_after, inventory=inventory,
                                    posttrade=True)
            pnl = result["terminal_pnl"]
            if derivative:
                funded, dx, dq = torch.autograd.grad(pnl.sum(), (leaf, cash_after, inventory))
                return (pnl.detach().reshape(queries, width), dx.detach().reshape(queries, width),
                        (dq.detach()/spot).reshape(queries, width, spot.shape[-1]),
                        funded.detach().reshape(queries, width, spot.shape[-1]))
        return (pnl.detach().reshape(queries, width),)

    def samples(self, target, derivative):
        chunks, start = [], 0
        while start < len(self.bank):
            width = min(self.owner.scenario_chunk, len(self.bank)-start)
            try:
                part = self._sample_chunk(target, self.bank[start:start+width], derivative)
            except torch.OutOfMemoryError:
                if width <= 1 or not self.spot.is_cuda:
                    raise
                self.owner.scenario_chunk = max(1, width//2)
                self.owner.reductions += 1
                part = None
            if part is None:
                # 실패한 연산 그래프가 해제된 뒤에 같은 경로 구간을 작은 묶음으로 다시 계산합니다.
                with torch.cuda.device(self.spot.device):
                    torch.cuda.empty_cache()
                continue
            chunks.append(part)
            start += width
        result = tuple(torch.cat(fields, dim=1) for fields in zip(*chunks))
        return result if derivative else result[0]
