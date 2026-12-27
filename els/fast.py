"""다수 경로의 같은 계약을 함께 계산하는 부모 학습·평가 원장.

시점 순서가 명시적인 기준 원장은 engine.rollout이다. 이 모듈은 각 상환 관측일
사이에서 날짜별 무거래구간을 한꺼번에 구한 다음 직전 보유량을 순서대로 반영한다.
장부 계산은 float64를 유지하고 신경망 계산만 그 가중치의 자료형을 사용한다.
"""
import torch

from . import engine, models

BLOCK = 65536  # 신경망 한 번에 넣는 '경로 × 생존 거래일' 행 수


def project(h, bounds):
    """구간 투영의 누적 합성을 병렬 계산한다.

    직전 보유량이 양 끝과 정확히 같으면 거래하지 않고 기존 보유량의 미분을 유지한다.
    비교 결과 자체에는 기울기를 전파하지 않는다.
    """
    with torch.no_grad():
        low, high = bounds.detach().chunk(2, dim=-1)
        a, b = low, high
        d = 1
        while d < a.shape[1]:
            x = torch.clamp(a[:, :-d], min=a[:, d:], max=b[:, d:])
            y = torch.clamp(b[:, :-d], min=a[:, d:], max=b[:, d:])
            a = torch.cat((a[:, :d], x), 1)
            b = torch.cat((b[:, :d], y), 1)
            d *= 2
        q = torch.clamp(h.detach()[:, None], min=a, max=b)
        if not (bounds.requires_grad or h.requires_grad):
            return q
        prev = torch.cat((h.detach()[:, None], q[:, :-1]), 1)
        buy = prev < low
        moved = buy | (prev > high)
        idx = torch.arange(1, q.shape[1] + 1, device=q.device)[None, :, None]
        pick = (idx * moved).cummax(1).values
    # 마지막 실제 주문일의 경계값에만 현재 보유량의 미분을 전달한다.
    low, high = bounds.chunk(2, dim=-1)
    return torch.cat([h[:, None], torch.where(buy, low, high)], 1).gather(1, pick)


def sequential(h, bounds):
    """검증용 일자별 투영. project와 순전파 및 역전파가 일치해야 한다."""
    rows = []
    for b in bounds.unbind(1):
        low, high = b.chunk(2, -1)
        h = torch.where(h < low, low, torch.where(h > high, high, h))
        rows.append(h)
    return torch.stack(rows, 1)


def joint(m, c, net, z, premium, backward=False, u=None, *, direct=False):
    """발행 상태에서 실제 상환 시점까지 할인한 자기금융 원장을 계산한다.

    backward=True면 한 묶음 전체의 목적함수를 미분한다. 경제적 계약 원금은
    내부적으로 100이다. 프리미엄은 발행 시 한 번만 더하고 평가일 청산과
    실제 지급일의 부채 할인은 따로 계산한다. 학습용 앵커에는 거래비용을 부과하지 않는다.
    """
    if backward and not torch.is_grad_enabled():
        raise RuntimeError("역전파에는 자동 미분이 필요합니다.")
    if z.ndim != 3 or not len(z) or z.shape[1] < c.T or z.shape[2] != m.dim:
        raise ValueError("난수 배열은 [경로, 일수, 자산 수] 형태여야 합니다.")
    n = len(z)
    days = z.device
    fee = torch.zeros_like(m.fee) if net.kind == "anchor" else m.fee
    # 수수료가 같을 때는 합계에 한 번 곱한다. 기존 8개 대표상품의 연산 순서를 유지한다.
    common = bool(torch.all(fee == fee[0]))
    ids = torch.arange(n, device=days)
    s0 = z.new_full((n, m.dim), 100.)
    h = z.new_zeros((n, m.dim))
    gains = z.new_zeros(n)
    fees, turn, maximum, sat, active = [gains.clone() for _ in range(5)]
    hit = torch.full((n,), c.initial_hit, device=days, dtype=torch.bool)
    elig = c.initial_eligibility(n)
    start = 0
    output = {}
    order = []
    tape = []
    for end in (*c.call_days, c.T):
        if not c.hedge_days[start]:
            raise ValueError("현재 묶음 계산은 발행일과 중간 상환 관측일의 거래를 전제합니다.")
        sub = z[:, start:end]
        path = m.path_segment(s0, sub, start)
        worst, hits, eligs = c.segment_states(path, start, hit, elig)
        # event는 구간 끝의 청산과 생존 경로 구분에만 사용한다.
        event = c.event(end, worst, hits[:, -1], eligs[:, -1])
        ss = torch.cat([s0[:, None], path], 1)
        ii = [d for d in range(start, end) if c.hedge_days[d]]
        ix = torch.tensor(ii, device=days)
        off = ix - start
        dt = m.discount[start:end + 1]
        daily = dt[1:, None] * path * (1. + m._dividend[start:end]) - dt[:-1, None] * ss[:, :-1]
        # 중간의 비거래일에도 보유 자산 가격 변화와 배당 상당액이 누락되지 않도록 누적한다.
        gainsum = torch.cat((torch.zeros_like(s0[:, None]), daily.cumsum(1)), 1)
        g = torch.diff(torch.cat((gainsum[:, off], gainsum[:, -1:]), 1), dim=1)
        spot = ss[:, off]
        ki = torch.cat((hit[:, None], hits), 1)[:, off]
        live = torch.cat((elig[:, None], eligs), 1)[:, off]
        x = models.features(m, c, ix, spot, ki, live).to(next(net.parameters()).dtype)
        chunks = []
        for row in x.split(BLOCK):
            with torch.set_grad_enabled(backward and direct):
                raw = net(row)
            if backward and not direct:
                # 원장 미분을 끝낸 후 같은 입력으로 신경망을 재계산하여 GPU 메모리를 절약한다.
                raw.requires_grad_(True)
                tape.append((row, raw))
            chunks.append(raw)
        b = torch.cat(chunks).view(len(ids), len(ii), -1)
        q = (sequential(h, b) if direct else project(h, b)) if net.band else b
        dq = q - torch.cat((h[:, None], q[:, :-1]), 1)
        traded = spot * dq.abs()
        volume = traded.sum(2)
        gains = gains + (q * g).sum((1, 2))
        if common:
            fees = fees + fee[0] * (volume * m.discount[ix]).sum(1)
        else:
            fees = fees + ((traded * fee).sum(2) * m.discount[ix]).sum(1)
        turn = turn + volume.detach().sum(1)
        maximum = torch.maximum(maximum, q.detach().abs().amax((1, 2)))
        if net.cap is not None:
            sat = sat + (q.detach().abs() >= .95 * net.cap).sum((1, 2))
        active = active + len(ii) * m.dim
        stop = (event != 0).nonzero(as_tuple=True)[0]
        if len(stop):
            close_by_asset = ss[stop, -1] * q[stop, -1].abs()
            close = close_by_asset.sum(1)
            if common:
                cost = fees[stop] + fee[0] * m.discount[end] * close
            else:
                cost = fees[stop] + m.discount[end] * (close_by_asset * fee).sum(1)
            due = c.payout(end, worst[stop], event[stop], "whole")
            pv = premium + gains[stop] - cost - c.pay_df[end] * due
            info = dict(
                discounted_pnl=pv, terminal_pnl=pv / m.discount[c.T], discounted_fees=cost.detach(),
                turnover=turn[stop] + close.detach(), max_holding=maximum[stop], payout=due,
                ki_hit=hits[stop, -1], event_code=event[stop],
                redemption_day=torch.full_like(event[stop], end), redemption_worst=worst[stop],
                saturation_count=sat[stop], active_count=active[stop],
            )
            for key, v in info.items():
                output.setdefault(key, []).append(v)
            order.append(ids[stop])
        keep = (event == 0).nonzero(as_tuple=True)[0]
        if not len(keep):
            break
        ids, z, s0, h, hit, elig, gains, fees, turn, maximum, sat, active = (
            v[keep] for v in (
                ids, z, ss[:, -1], q[:, -1], hits[:, -1], c.expire(eligs[:, -1], end),
                gains, fees, turn, maximum, sat, active,
            )
        )
        start = end

    # 순서를 상환일 기준에서 최초 난수의 경로 번호 기준으로 복구한다.
    sort = torch.cat(order).argsort()
    if len(sort) != n:
        raise ValueError("일부 경로의 상환 원장이 없습니다.")
    out = {k: torch.cat(v)[sort] for k, v in output.items()}
    if backward:
        loss = -out["discounted_pnl"]
        obj = loss.square()
        if net.kind != "anchor":
            if u is None:
                raise ValueError("공동 손실에는 99% 임계값 u가 필요합니다.")
            # MSE/7.9 + λ CVaR99/3.49에 7.9를 곱한 원래 학습식.
            # 100은 1/(1−0.99)이며 액면과 무관하다.
            obj = obj + (m.lam * 7.9 / 3.49) * (u + 100. * (loss - u).relu())
        obj.mean().backward()
        for x, b in tape:
            net(x).backward(b.grad)
    return {k: v.detach() for k, v in out.items()}


def batch(m, c, net, z, premium, backward=False, u=None):
    """저장 부담을 줄이기 위한 학습용 네 가지 경로별 결과."""
    with torch.set_grad_enabled(backward):
        out = joint(m, c, net, z, premium, backward, u)
    return {k: out[k] for k in ("discounted_pnl", "discounted_fees", "turnover", "max_holding")}


@torch.no_grad()
def evaluate_batch(m, c, net, z, premium):
    """부모 정책, 무헤지(None), 순차 정책을 동일한 상환 원장에서 평가한다."""
    if isinstance(net, models.Policy):
        return joint(m, c, net, z, premium)
    counts = z.new_zeros(len(z))
    active = counts.clone()

    def track(day, ids, spot, ki, elig, h, q):
        active[ids] += m.dim
        counts[ids] += (q.abs() >= .95 * m.cap).sum(1)

    out = engine.rollout(m, c, net, z, premium=premium, on_trade=track)
    out.update(saturation_count=counts, active_count=active)
    return out
