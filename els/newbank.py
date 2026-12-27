"""동일한 상태에서 여러 주문을 비교할 때 공통 계산을 재사용하는 모듈입니다.

시장경로·상환 조건·부모 구간은 현재 주문과 독립입니다. 내부 난수 묶음마다
이를 한 번 계산하고, 주문이 바뀔 때에는 구간 투영, 거래비용과 손익만 다시 계산합니다.
이 가속은 부모 구간 자체가 현금 또는 보유량에 의존하지 않을 때만 가능합니다.
가격 경계를 매끄럽게 만드는 Soft 근사 없이 계약의 Hard 규칙을 사용합니다.
"""
import torch
from . import engine, models


def _prefix(bounds):
    # 구간 투영을 잇달아 적용해도 하나의 구간 투영이 됩니다.
    # 미래 각 시점까지의 합성 구간을 병렬 계산하여 날짜를 순회하는 비용을 줄입니다.
    lo, hi = bounds.chunk(2, -1)
    d = 1
    while d < lo.size(1):
        lo, hi = (torch.cat((a[:, :d], torch.clamp(a[:, :-d], lo[:, d:], hi[:, d:])), 1)
                  for a in (lo, hi))
        d *= 2
    return lo, hi


def _bounds(m, c, net, ix, prices, hit, elig):
    width = len(ix)
    dtype = next(net.parameters()).dtype
    parts = []
    # 부모와 내부 시장경로의 특성 계산이 일치하도록 부모의 시장 설정을 따릅니다.
    m = getattr(net, "market", m)
    # 외부 상태와 내부 경로 수가 커져도 특성 텐서를 작은 단위로 만듭니다.
    for i in range(0, len(prices), max(1, 524288 // width)):
        sub = slice(i, i + max(1, 524288 // width))
        x = models.features(m, c, ix, prices[sub], hit[sub], elig[sub]).to(dtype)
        parts.extend(net(block) for block in x.split(131072))
    return _prefix(torch.cat(parts).view(len(prices), width, 2*m.dim))


class Tape:
    @torch.no_grad()
    def __init__(self, owner, step, spot, ki, elig, inventory, cash, bank):
        self.spot, self.anchor, self.cash = spot, inventory, cash
        self.rate = owner.market.fee
        self.uniform_fee = owner.market.uniform_fee
        m, c = owner.asof, owner.contract
        self.dk, self.dt = m.discount[step], m.discount[c.T]
        if not owner.parent.band:
            raise ValueError("Tape requires an exogenous band parent")
        self.parts = []
        bank = engine._shocks(m, c, bank, step)
        for normals in bank.split(owner.scenario_chunk):
            width = len(normals)
            ids = torch.arange(len(spot) * width, device=spot.device)
            s, hit, live = (v.repeat_interleave(width, 0) for v in (spot, ki, elig))
            start, segments, order = step, [], []
            for end in (*c.call_days, c.T):
                if end <= start:
                    continue
                z = normals[:, start-step:end-step].index_select(0, ids % width)
                path = m.path_segment(s, z, start)
                worst, hits, lives = c.segment_states(path, start, hit, live)
                event = c.event(end, worst, hits[:, -1], lives[:, -1])
                stop = event.nonzero(as_tuple=True)[0]
                keep = (event == 0).nonzero(as_tuple=True)[0]
                paid = c.pay_df[end] * c.payout(end, worst[stop], event[stop], "whole")
                close = self.rate * m.discount[end] * path[stop, -1]
                order.append(ids[stop])
                ss = torch.cat((s[:, None], path), 1)
                df = m.discount[start:end+1]
                daily = (df[1:, None] * path * (1. + m._dividend[start:end])
                         - df[:-1, None] * ss[:, :-1])
                days = [d for d in range(start, end) if c.hedge_days[d] and d != step]
                if days:
                    ix = torch.tensor(days, device=spot.device)
                    off = ix - start
                    # 다음 거래일까지 여러 날이 있어도 오늘의 보유량이 구간 전체의
                    # 할인 손익과 배당을 받습니다. 거래가 허용되는 날짜만 구간을 끊습니다.
                    prefix = torch.cat((torch.zeros_like(s[:, None]), daily.cumsum(1)), 1)
                    gain = torch.cat((prefix[:, :1], prefix[:, off], prefix[:, -1:]), 1).diff(dim=1)
                    prices = ss[:, off]
                    fee = self.rate * m.discount[ix, None] * prices
                    lo, hi = _bounds(m, c, getattr(owner, "inner_parent", owner.parent), ix, prices,
                                     torch.cat((hit[:, None], hits), 1)[:, off],
                                     torch.cat((live[:, None], lives), 1)[:, off])
                    del prefix, prices
                else:
                    gain = daily.sum(1, keepdim=True)
                    lo = hi = fee = None
                segments.append((gain, lo, hi, fee, stop, keep, paid, close))
                if not len(keep):
                    break
                ids, s = ids[keep], path[keep, -1]
                hit, live = hits[keep, -1], c.expire(lives[keep, -1], end)
                start = end
                del daily, ss, hits, lives, path, z
            sort = torch.cat(order).argsort()
            if len(sort) != len(spot) * width:
                raise RuntimeError("Incomplete redemption tape")
            self.parts.append((width, segments, sort))

    @torch.no_grad()
    def samples(self, target, derivative, rows=None):
        # 일부 상태만 탐색할 때에도 부모 신경망을 다시 실행할 필요가 없습니다.
        if rows is not None:
            target_all = self.anchor.clone()
            target_all[rows] = target
            target = target_all
        # 자산별로 비용률을 곱합니다. 모든 비용률이 같을 때에는 원 실험과
        # 정확히 같은 연산 순서를 유지해 부동소수점 반올림 차이를 줄입니다.
        traded = self.spot * (target - self.anchor).abs()
        fee_now = (self.rate[0] * traded.sum(1) if self.uniform_fee
                   else (self.rate * traded).sum(1))
        initial = self.dk * (self.cash + (self.spot * self.anchor).sum(1) - fee_now)
        pnls, grads = [], []
        for width, segments, sort in self.parts:
            h, pv = target.repeat_interleave(width, 0), initial.repeat_interleave(width, 0)
            values, slopes = [], []
            if derivative:
                grad = torch.zeros_like(h)
                active = torch.ones_like(h, dtype=torch.bool)
            for gain, lo, hi, fee, stop, keep, paid, close in segments:
                if lo is None:
                    pv = pv + (gain[:, 0] * h).sum(1)
                    if derivative:
                        grad = grad + active * gain[:, 0]
                else:
                    pos = torch.cat((h[:, None], torch.clamp(h[:, None], lo, hi)), 1)
                    change = pos.diff(dim=1)
                    pv = pv + (gain * pos).sum((1, 2)) - (fee * change.abs()).sum((1, 2))
                    h = pos[:, -1]
                    if derivative:
                        # 구간 경계와 같은 수량은 유지합니다. 실제로 처음 매매한
                        # 시점부터 이후 수량의 민감도는 0이지만 그 최초 수수료에는
                        # 종전 수량이 들어가므로 미분에도 그 한 거래가 남습니다.
                        moved = (change != 0).cumsum(1, dtype=torch.int32)
                        dep = torch.cat((active[:, None], active[:, None] & (moved == 0)), 1)
                        grad = (grad + (dep * gain).sum(1)
                                + (dep[:, :-1] * fee * change.sign()).sum(1))
                        active = dep[:, -1]
                if len(stop):
                    values.append(pv[stop] - paid - (close * h[stop].abs()).sum(1))
                    if derivative:
                        slopes.append(grad[stop] - active[stop] * close * h[stop].sign())
                if not len(keep):
                    break
                pv, h = pv[keep], h[keep]
                if derivative:
                    grad, active = grad[keep], active[keep]
            pnls.append(torch.cat(values)[sort].view(len(target), width))
            if derivative:
                grads.append(torch.cat(slopes)[sort].view(len(target), width, target.shape[-1]))
        pnl = torch.cat(pnls, 1) / self.dt
        if not derivative:
            return pnl if rows is None else pnl[rows]
        # 기준 원장과 같이 금일 수수료는 손익에 포함하고, 수수료의 방향미분은
        # joint_stage2에서 처리합니다. risky는 자산 수량이 아닌 거래금액 단위입니다.
        funded = torch.cat(grads, 1) / self.dt
        dx = (self.dk / self.dt).expand_as(pnl)
        risky = funded / self.spot[:, None] + dx[:, :, None]
        out = pnl, dx, risky, funded
        return out if rows is None else tuple(x[rows] for x in out)
