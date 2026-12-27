"""고정 최소분산 앵커, 잔차 무거래구간 및 시드 앙상블.

계약·시장 시나리오마다 한 번 학습한다. 자산 수 d와 리자드 관측 슬롯 수 L은
독립적이다. 대표 계약은 d=L=3이고 입력 32개 및 상태 사전 키를 그대로 유지한다.
시점 t의 특성은 그날까지 확인한 가격·터치 이력과 약정 정보만 쓴다.
"""
import math

import torch
from torch import nn

from .legacy import _network

WIDTH = 200
FEATURES = 32  # 대표 8개 상품의 기존 체크포인트 입력 너비


def feature_count(dim, lz_dim):
    """로그가격 d개, 배리어 거리 6d개, 자격 L개, 공통 변수 8개."""
    if dim < 1 or lz_dim < 1:
        raise ValueError("자산 수와 리자드 상태 슬롯 수는 양수여야 합니다.")
    return 7 * dim + lz_dim + 8


def calendar(m, c):
    """거래일별 시간 및 배리어 상수만 캐시한다. 미래 실현 상환일은 쓰지 않는다."""
    if hasattr(c, "_calendar"):
        return c._calendar
    stamps = [m.years(x) for x in m.dates]
    t = stamps[c.T]
    cache = []
    for d in range(c.T):
        # 당일 평가를 이미 마치고 존속하는 경로에만 다음 주문이 필요하다.
        j = next((d1 for d1 in c.call_days if d1 > d), c.T)
        live = [float(d < z) for z in c.lizard_days]
        obs = next((z for z in c.lizard_days if z > d), c.T)
        lz = obs in c.lizard_days
        cache.append([
            stamps[d] / t, (t - stamps[d]) / t, (stamps[j] - stamps[d]) / t,
            math.sqrt(stamps[j] - stamps[d]), math.sqrt(t - stamps[d]),
            math.sqrt(stamps[d + 1] - stamps[d]), math.sqrt(stamps[obs] - stamps[d]),
            c.schedule[j]["barrier"], c.ki_barrier or 1., c.strike,
            c.lizard_barriers.get(obs, 1.), float(lz), *live, *([0.] * (c.lz_dim - len(live)))
        ])
    c._calendar = m.sigma.new_tensor(cache)
    return c._calendar


def features(m, c, days, spot, hit, elig):
    """경로·날짜별로 관측한 상태를 신경망의 한 행으로 변환한다.

    spot은 [경로, 날짜, 자산], hit는 [경로, 날짜], elig는 [경로, 날짜, 리자드 슬롯].
    days는 공통 거래일의 인덱스 벡터 또는 슬라이스다. 경로 시뮬레이터는 미리
    미래가격을 만들더라도 이 함수가 t일에 접근하는 시세는 t일의 관측값뿐이다.
    """
    k = calendar(m, c)[days].unsqueeze(0)
    rat = c.ratios(spot)
    logs = rat.log()
    n = len(spot)
    top = rat.sort(dim=-1).values
    # 1스타는 최저와 차저 자산 간 격차가 정의되지 않으므로 0으로 둔다.
    gap = top[:, :, 1:2] - top[:, :, :1] if m.dim > 1 else torch.zeros_like(top[:, :, :1])
    sigma = m.sigmas[days] if hasattr(m, "sigmas") else m.sigma

    def dist(b, t):
        # 배리어까지의 로그거리를 현재 변동성 × sqrt(잔존 연수)로 표준화한다.
        # asinh로 먼 배리어의 입력 크기를 줄이고, 아주 가까운 구간의 부호를 보존한다.
        scale = (sigma * k[:, :, t:t + 1]).clamp_min(1.e-15)
        return torch.asinh((logs - k[:, :, b:b + 1].log()) / scale).clamp(-6., 6.)

    ki = hit.unsqueeze(-1).to(spot)
    alive_ki = (1. - ki) * float(c.ki)
    live = k[:, :, 12:12 + c.lz_dim]
    liz = elig.to(spot) * live
    # 가장 가까운 미경과 회차의 자격만 거리 변수에 적용한다. 다음 자격을 미리 쓰지 않는다.
    first_live = (live.cumsum(-1) == 1).to(liz) * live
    eligible_next = (liz * first_live).sum(-1, keepdim=True) * k[:, :, 11:12]
    x = torch.cat([
        logs, k[:, :, :3].expand(n, -1, -1), ki, liz, top[:, :, :1] - 1., gap,
        dist(7, 3), dist(9, 4), dist(8, 5) * alive_ki, dist(8, 4) * alive_ki,
        dist(10, 5) * eligible_next, dist(10, 6) * eligible_next, alive_ki, eligible_next,
    ], dim=-1)
    return x.reshape(-1, feature_count(m.dim, c.lz_dim))


def _set_limit(module, cap):
    """한도는 모형 입력 조건이다. 기존 가중치 파일에는 저장하지 않는다."""
    if torch.is_tensor(cap):
        if cap.ndim > 1 or cap.numel() not in (1, module.dim):
            raise ValueError("보유량 한도는 스칼라 또는 자산별 벡터여야 합니다.")
        if not torch.isfinite(cap).all() or (cap < 0).any():
            raise ValueError("보유량 한도는 유한한 비음수여야 합니다.")
        module.register_buffer("cap", cap.detach().double().clone(), persistent=False)
    else:
        if cap is not None and (not math.isfinite(cap) or cap < 0):
            raise ValueError("잘못된 보유량 한도입니다.")
        module.cap = cap


class Policy(nn.Module):
    """anchor는 무비용 최소분산 보유량, res는 앵커를 보정하는 무거래구간을 학습한다.

    입력은 발행 시 100으로 정규화한 자산 기준이다. 앵커의 출력은 자산당 1개,
    잔차망 출력은 자산당 4개이다. 실제 매매는 구간에 직전 보유량을 투영한 뒤 결정한다.
    """

    def __init__(self, kind, cap, anchor=None, seed=42, dim=3, lz_dim=3):
        super().__init__()
        if kind not in ("anchor", "clipped", "band", "res"):
            raise ValueError(kind)
        if (kind in ("clipped", "res")) != (anchor is not None):
            raise ValueError("clipped 및 res에만 앵커가 필요합니다.")
        if kind != "anchor" and cap is None:
            raise ValueError("무거래구간과 한도 적용 앵커에는 한도가 필요합니다.")
        self.kind, self.dim, self.lz_dim = kind, dim, lz_dim
        _set_limit(self, cap)
        if anchor is not None:
            if anchor.kind != "anchor" or (anchor.dim, anchor.lz_dim) != (dim, lz_dim):
                raise ValueError("앵커와 잔차망의 상태 차원이 다릅니다.")
            anchor.eval().requires_grad_(False)
        self.anchor = anchor
        self.band = kind in ("band", "res")
        if kind == "clipped":
            return
        inputs = feature_count(dim, lz_dim) + dim * int(kind == "res")
        self.net = _network(inputs, dim if kind == "anchor" else 4 * dim, WIDTH, 3, seed)
        # 초기 구간은 앵커 주위 폭 0.005다. 영 앵커인 경우 작은 잔차로 학습을 시작한다.
        with torch.no_grad():
            if kind == "band" or (
                kind == "res" and not torch.count_nonzero(anchor.net[-1].weight)
                and not torch.count_nonzero(anchor.net[-1].bias)
            ):
                self.net[-1].weight[:dim].zero_()
                self.net[-1].weight[dim:2 * dim].mul_(.1)
                self.net[-1].weight[2 * dim:].zero_()
            else:
                self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
            if self.band:
                self.net[-1].bias[2 * dim:].fill_(math.log(math.expm1(.005)))

    def train(self, mode=True):
        super().train(mode)
        if self.anchor is not None:
            self.anchor.eval()
        return self

    def forward(self, x):
        if self.kind == "anchor":
            return self.net(x.to(self.net[0].weight.dtype)).double()
        if self.anchor is not None:
            with torch.no_grad():
                a = self.anchor(x).clamp(-self.cap, self.cap)
            if self.kind == "clipped":
                return a
            x = torch.cat([x.to(a), torch.asinh(a)], dim=1)
        else:
            a = 0.
        z = self.net(x.to(self.net[0].weight.dtype)).double()
        return bands(z, a, self.cap)


def bands(raw, a, cap):
    """앵커 배수와 잔차로 중심을 정하고 양쪽 폭을 각각 양수로 만든다."""
    g, r, bm, bp = raw.double().chunk(4, dim=-1)
    center = 2. * g.sigmoid() * a + r
    lo = center - nn.functional.softplus(bm)
    hi = center + nn.functional.softplus(bp)
    # 자산별 한도는 길이 d다. 하단과 상단을 따로 제한해 길이 2d로 합친다.
    return torch.cat((lo.clamp(-cap, cap), hi.clamp(-cap, cap)), dim=-1)


class Ensemble(Policy):
    """하나의 동결 앵커와 직전 보유량을 공유하는 시드 앙상블.

    시드별로 한도를 적용한 구간의 양 끝을 각각 평균한다. 평균 구간에 단 한 번
    투영해야 체결과 비용도 한 계정에서 한 번만 발생한다.
    """

    def __init__(self, anchor, nets, cap=48):
        nn.Module.__init__(self)
        nets = list(nets)
        if not nets or len({id(net) for net in nets}) != len(nets) or anchor.kind != "anchor":
            raise ValueError("서로 다른 잔차망 한 개 이상과 공통 앵커가 필요합니다.")
        self.kind, self.dim, self.lz_dim = "ensemble", anchor.dim, anchor.lz_dim
        _set_limit(self, cap)
        self.band = True
        self.anchor = anchor
        self.nets = nn.ModuleList(nets)
        self.eval().requires_grad_(False)

    def forward(self, x):
        a = self.anchor(x).clamp(-self.cap, self.cap)
        v = torch.cat([x.to(a), torch.asinh(a)], dim=-1).to(self.nets[0][0].weight.dtype)
        mean = torch.stack([bands(net(v), a, self.cap) for net in self.nets]).mean(0)
        # 비정수 한도를 여러 번 합산하면 평균이 반올림 오차만큼 한도를 넘을 수 있다.
        # 앞서 시드별로 적용한 한도를 평균 뒤에도 수치적으로 보장한다.
        lo, hi = mean.chunk(2, dim=-1)
        return torch.cat((lo.clamp(-self.cap, self.cap), hi.clamp(-self.cap, self.cap)), -1)
