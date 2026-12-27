"""거래금액을 기준으로 매수·매도 후보를 구합니다.

파일명은 최초 MSE 실험과 대조하기 위한 이름입니다. 현재 solve에 전달되는 목적은
MSE와 CVaR 대리손실의 가중합이며, 행별로 보폭과 중단 시점을 결정합니다.
"""
import torch


def signed_proposal(order, gradient, fee_score, metric, spot, anchor, cap):
    """국소 이차모형 + 절댓값 비용 모형을 매수·매도 영역에서 따로 최소화합니다.

    order = (후보 보유량 - 현재 보유량) × 현재 가격입니다. 최종 보유 한도도
    동일한 금액 단위로 바꾼 뒤, 두 영역 중 더 낮은 손실을 갖는 후보를 고릅니다.
    수수료 계수가 음수가 되는 경우에도 두 영역을 모두 비교합니다.
    """
    lower, upper = (-cap - anchor) * spot, (cap - anchor) * spot
    center = order - gradient / metric
    sell = (center + fee_score / metric).clamp(min=lower, max=torch.zeros_like(order))
    buy = (center - fee_score / metric).clamp(min=torch.zeros_like(order), max=upper)
    def local(x):
        return .5 * metric * (x - center).square() + fee_score * x.abs()
    return torch.where(local(sell) <= local(buy), sell, buy)


def solve(oracle, parent):
    """한 번에 여러 시장 상태를 처리하되 서로의 후보나 채택 기준에 영향을 주지 않습니다."""
    cap = oracle.owner.market.cap
    spec = oracle.owner.spec
    if not (torch.isfinite(parent).all() and (parent.abs() <= cap).all() and (oracle.anchor.abs() <= cap).all()):
        raise ValueError("Residual DH candidate and incoming holdings must respect per-asset position limits")
    hold = oracle.anchor
    hold_score = oracle.objective(hold)
    current = parent
    parent_score, grad, fee, metric = oracle.differential(parent)
    use_hold = hold_score <= parent_score
    best = torch.where(use_hold[:, None], hold, parent)
    best_score = torch.minimum(hold_score, parent_score)
    trace = []
    def record(label, target, score):
        if oracle.owner.record_candidates:
            trace.append(dict(kind=label, target=target.detach().tolist(), mse=score.detach().tolist()))
    record("parent", parent, parent_score)
    record("hold", hold, hold_score)
    # 탐색이 끝난 행은 더 계산하지 않습니다. 기록용 배열에 채운 부모 주문은
    # 중복 검사에서 제거하므로 후보 수나 독립 검사 대상이 늘어나지 않습니다.
    def subset(rows):
        if len(rows) == len(parent):
            return oracle
        if hasattr(oracle,"subset"):
            return oracle.subset(rows)
        return type(oracle)(oracle.owner, oracle.step, oracle.spot[rows], oracle.ki[rows],
                            oracle.elig[rows], hold[rows], oracle.cash[rows], oracle.bank)

    current_score = parent_score
    active = torch.ones_like(use_hold)
    for iteration in range(spec.iterations):
        if iteration:
            rows = active.nonzero(as_tuple=True)[0]
            view = subset(rows)
            result = view.differential(current[rows])
            if view is oracle:
                current_score, grad, fee, metric = result
            else:
                oracle.gradient_calls += view.gradient_calls
                current_score = current_score.clone()
                current_score[rows], grad[rows], fee[rows], metric[rows] = result
        order = oracle.normalized_order(current)
        next_target = current
        accepted = torch.zeros_like(use_hold)
        pending = active
        for _ in range(spec.backtracks):
            proposal = signed_proposal(order, grad, fee, metric, oracle.spot, hold, cap)
            target = (hold + proposal / oracle.spot).clamp(-cap,cap)
            pending = pending & (target != current).any(1)
            rows = pending.nonzero(as_tuple=True)[0]
            if not len(rows):
                break
            view = subset(rows)
            if view is oracle:
                score = oracle.objective(target)
            else:
                score = parent_score.clone()
                score[rows] = view.objective(target[rows])
                oracle.value_calls += view.value_calls
                target = torch.where(pending[:, None], target, parent)
                if hasattr(oracle, "trials"):
                    if len(view.trials) != 1:
                        raise RuntimeError("Expected exactly one screened candidate column")
                    padded = tuple(full.index_copy(0, rows, part)
                                   for full, part in zip(oracle.trials[0], view.trials[0]))
                    oracle.trials.append(padded)
            record("proposal", target, score)
            better = pending & (score < best_score - spec.minimum_gain)
            best = torch.where(better[:, None],target,best)
            best_score = torch.where(better,score,best_score)
            accept = pending & (score < current_score - spec.minimum_gain)
            next_target = torch.where(accept[:,None],target,next_target)
            accepted |= accept
            pending = pending & ~accept
            if not pending.any():
                break
            # 개선이 없을 때 곡률 추정치를 키워 다음 후보의 이동 폭을 줄입니다.
            metric = torch.where(pending[:, None], metric*2., metric)
        if not accepted.any():
            break
        active = accepted
        current = next_target
    diag = dict(minimum_parent_gain=float((parent_score-best_score).min()),
                minimum_hold_gain=float((hold_score-best_score).min()),
                value_calls=oracle.value_calls, gradient_calls=oracle.gradient_calls,
                selected_mse=best_score.detach().tolist(), parent_mse=parent_score.detach().tolist(),
                hold_mse=hold_score.detach().tolist())
    if trace:
        diag["candidates"] = trace
    return best, diag
