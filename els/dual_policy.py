"""A 표본으로 주문 하나를 고른 뒤, 별도 B 표본에서 해당 주문과 부모를 비교합니다.

같은 표본에서 많은 후보 중 하나를 고르고 성능까지 판정하면 우연한 이득이 섞입니다.
A와 독립적인 B에서도 개선의 근거가 있어야 현재 주문을 바꿉니다. 이는 통계적
안전장치이며 모든 시장에서의 개선 또는 두 지표의 동시 감소를 보장하지 않습니다.
"""
import math

import torch

from .joint_stage2 import JointOracle, MSE_TARGET, CVAR_TARGET

# 표준정규분포의 95% 단측 임계값. 매 주문을 대상으로 하는 근사 상한입니다.
UPPER_Z = 1.6448536269514722
OUTCOMES = ("accepted", "reject_weighted", "inconclusive")
GATE_KEYS = ("decisions", "screen_none", "screened", "accepted_hold", "accepted_proposal",
             "screen_candidates", "screen_weighted", *OUTCOMES)


def _scores(oracle, terminal):
    """평가한 후보마다 두 성과 항만 남겨 저장량을 줄입니다. 판정용 임계값은 gate_u입니다."""
    loss = -terminal * oracle.owner.market.discount[oracle.owner.contract.T]
    return loss.square().mean(1), 100. * (loss - oracle.owner.gate_u).relu().mean(1)


class _JointWalk(JointOracle):
    def __init__(self, *args):
        super().__init__(*args)
        self.trials = []

    def samples(self, target, derivative):
        result = self._priced(target, derivative) if hasattr(self, "_priced") else super().samples(target, derivative)
        # 해법에서는 HOLD 평가 후 부모를 미분합니다. 후보 표에서는 부모가 항상
        # 0번 열이 되도록 부모를 앞에 삽입합니다. 재방문한 미분 지점은 제외합니다.
        if derivative and len(self.trials) == 1:
            self.trials.insert(0, (target, *_scores(self, result[0])))
        elif not derivative:
            self.trials.append((target, *_scores(self, result)))
        return result


def _weighted(mse, tail, lamb):
    # 두 주문에 공통인 λ·gate_u/3.49 항은 차이에서 상쇄됩니다.
    return mse / MSE_TARGET + (lamb / CVAR_TARGET) * tail


def _screen(trials, rule, lamb, tolerance):
    """A 표본의 중복 후보를 제외하고 상태마다 최대 하나만 B로 넘깁니다."""
    targets, mse, tail = (torch.stack(column, dim=1) for column in zip(*trials))
    if not (torch.isfinite(mse).all() and torch.isfinite(tail).all()):
        raise FloatingPointError("Nonfinite screening score")
    columns = torch.arange(targets.shape[1], device=targets.device)
    same = (targets[:, :, None] == targets[:, None, :]).all(-1)
    seen = (same & (columns[:, None] > columns[None, :])).any(-1)
    unique = ~seen & (columns > 0)
    dm, dc = mse - mse[:, :1], tail - tail[:, :1]
    counts = {"screen_candidates": unique.sum()}
    if rule != "weighted":
        raise ValueError("Unsupported decision rule")
    else:
        score = _weighted(dm, dc, lamb)
        eligible = unique & (score < -tolerance)
        counts["screen_weighted"] = (unique & ~eligible).sum()
    # 개선 후보가 하나도 없으면 점수가 모두 무한대입니다. argmin은 0번 부모를 반환합니다.
    index = score.masked_fill(~eligible, torch.inf).argmin(1)
    finalist = targets[torch.arange(len(targets), device=index.device), index]
    return finalist, index, counts


def _upper(paired):
    mean = paired.mean(1)
    return mean, mean + UPPER_Z * paired.std(1, unbiased=True) / math.sqrt(paired.shape[1])


def _guard(parent_loss, candidate_loss, gate_u, rule, lamb, tolerance, trace=None):
    """B 표본에서 후보 점수 − 부모 점수의 상한과 평균을 검사합니다.

    인접한 Z와 -Z가 독립 표본이 아니므로 두 관측의 차이를 각각 계산한 뒤
    두 차이의 평균을 한 표본으로 처리합니다. 표준오차의 분모는 쌍 개수의 제곱근입니다.
    """
    if (parent_loss.ndim != 2 or candidate_loss.shape != parent_loss.shape
            or parent_loss.shape[1] < 4 or parent_loss.shape[1] % 2):
        raise ValueError("The guard needs two or more antithetic pairs per state")
    n = len(parent_loss)
    parent_excess = (parent_loss - gate_u).relu()
    candidate_excess = (candidate_loss - gate_u).relu()
    dm = (candidate_loss.square() - parent_loss.square()).reshape(n, -1, 2).mean(2)
    dc = (100. * (candidate_excess - parent_excess)).reshape(n, -1, 2).mean(2)
    if not (torch.isfinite(dm).all() and torch.isfinite(dc).all()):
        raise FloatingPointError("Nonfinite independent paired comparison")
    if rule != "weighted":
        raise ValueError("Unsupported decision rule")
    else:
        mean, upper = _upper(_weighted(dm, dc, lamb))
        accept = (upper <= 0.) & (mean < -tolerance)
        if trace is not None:
            trace.update(mean=mean.tolist(), upper=upper.tolist(),
                         delta_mse=dm.mean(1).tolist(), delta_tail=dc.mean(1).tolist(),
                         accepted=accept.tolist())
        outcomes = dict(accepted=accept, reject_weighted=mean > 0.,
                        inconclusive=~accept & (mean <= 0.))
    return accept, {key: mask.sum() for key, mask in outcomes.items()}
