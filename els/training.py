"""발행 상태에서 학습하고 독립 검증한 부모 정책을 만드는 단일 계약용 절차.

1. 무비용 최소분산 앵커를 학습하고 가장 좋은 검증 가중치를 고정한다.
2. 같은 앵커를 공유한 잔차망을 시드별로 학습한다. 손실은 할인 손익의 MSE와
   Rockafellar–Uryasev 99% 손실을 합산한 값이다.
3. 앙상블을 동결하고 제안용 및 검사 전용 경로에서 임계값을 따로 추정한다.

이 모듈은 최종 평가 경로, 역사 시세, 결과표를 읽지 않는다. 예시보다 경로 수를
줄이면 실행 흐름은 같아도 통계적 정밀도가 달라진다는 점에 유의한다.
"""
import copy
import hashlib
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from .fast import batch
from .metrics import atomic, metrics, read, save_json, seed_for, sha
from .models import Ensemble, Policy


def check(test, message):
    if not test:
        raise ValueError(message)


def shocks(m, n, *tag, seed=42):
    """경로 2i와 2i+1은 부호만 반대인 한 쌍이다. 학습, 검증, 교정의 난수 이름을 분리한다.

    시드와 단계 이름, 묶음 번호에서 매번 같은 경로를 만들기 때문에 중단 후 재개해도
    다른 시뮬레이션을 건너뛰거나 과거 경로를 중복 사용하지 않는다.
    """
    check(n > 0 and n % 2 == 0, "대칭 난수 생성에는 양의 짝수 경로 수가 필요합니다.")
    r = np.random.Generator(np.random.PCG64(seed_for(seed, *tag)))
    z = r.standard_normal((n // 2, m.steps, m.dim))
    return np.stack((z, -z), axis=1).reshape(n, m.steps, m.dim)


EARLY_STREAM = 'mv-early-v1'
KEYS = ('discounted_pnl', 'discounted_fees', 'turnover', 'max_holding')
MIN_UPDATES = 1000
PATIENCE = 6
REDUCE_AFTER = 3
MIN_GAIN = .002
LR_FACTOR = .3
MAX_ROLLBACKS = 3


def observe(monitor, score, k):
    """최저점은 매번 저장하고, 0.2% 이상 개선됐을 때만 조기 종료 대기를 초기화한다."""
    best = monitor.get('best_score')
    improved = best is None or score < best
    if improved:
        monitor.update(best_score=score, best_step=k)
    ref = monitor.get('reference')
    if ref is None or ref-score >= MIN_GAIN*max(1.e-12, abs(ref)):
        monitor.update(reference=score, patience=0)
    else:
        monitor['patience'] += 1
    monitor['severe'] = (monitor.get('severe', 0)+1 if best is not None
                         and score > best + 2*max(1., abs(best)) else 0)
    return improved


def score_panel(book, anchor, gamma, lam):
    """검증 시에는 학습 중 u 대신 검증 표본 자체의 상위 1% 평균 손실을 쓴다."""
    row = metrics(book, gamma)
    row['objective'] = row['mse'] if anchor else row['mse']+(lam * 7.9 / 3.49)*row['he_cvar99']
    if not all(math.isfinite(x) for x in row.values()):
        raise FloatingPointError('nonfinite validation metric')
    return row


@torch.no_grad()
def validate(m, c, net, device, premium, anchor, report, paths, rows, *, seed=42):
    """고정 독립 검증 경로 전체를 합친 뒤 한 번만 CVaR를 계산한다."""
    net.eval()
    parts = []
    report(0)
    for start in range(0, paths, rows):
        n = min(rows, paths-start)
        z = torch.from_numpy(shocks(m, n, EARLY_STREAM, start, seed=seed)).to(device)
        b = batch(m, c, net, z, premium)
        parts.append(torch.stack([b[name] for name in KEYS]).double().cpu().numpy())
        report(start+n)
    values = np.concatenate(parts, axis=1)
    check(values.shape == (len(KEYS), paths), 'validation length')
    if not np.isfinite(values).all():
        raise FloatingPointError('nonfinite validation ledger')
    return score_panel(dict(zip(KEYS, values)), anchor, 1./float(m.discount[c.T]), m.lam)


def trainable(net):
    return [p for p in net.parameters() if p.requires_grad]


def run_gradient(m, c, net, z, premium, u):
    net.zero_grad(set_to_none=True)
    if u is not None:
        u.grad = None
    result = batch(m, c, net, z, premium, backward=True, u=u)
    pnl = result['discounted_pnl'].detach().double()
    check(pnl.shape == (len(z),), 'training batch shape')
    grads = [p.grad for p in trainable(net)]
    check(grads and all(g is not None for g in grads), 'disconnected policy parameters')
    check(u is None or u.grad is not None, 'disconnected RU threshold')
    flat = torch.cat([g.detach().reshape(-1) for g in grads]).double()
    return pnl, flat


def finite_gradient(pnl, flat, u):
    good = torch.isfinite(pnl).all() & torch.isfinite(flat).all()
    return bool(good if u is None else good & torch.isfinite(u.grad))


def gradient(m, c, net, z, premium, u):
    """한 업데이트 전체 경로에서 단 한 번 미분하고 전역 기울기 노름을 제한한다.

    비유한 값이 생기면 같은 묶음을 float64로 재계산한다. 두 가격 원장이 수치
    허용 범위 안에서 일치할 때만 재계산 기울기를 채택한다. 원래 학습 규칙상
    CVaR 임계값 u는 별도 Adam 그룹이므로 망의 노름 제한에 포함하지 않는다.
    """
    pnl, flat = run_gradient(m, c, net, z, premium, u)
    wide = not finite_gradient(pnl, flat, u)
    if wide:
        clone = copy.deepcopy(net).double()
        threshold = None if u is None else torch.nn.Parameter(u.detach().clone())
        other, flat = run_gradient(m, c, clone, z, premium, threshold)
        if not (finite_gradient(other, flat, threshold)
                and torch.allclose(pnl, other, atol=5.e-3, rtol=1.e-3)):
            raise FloatingPointError('invalid gradient or inconsistent double replay')
        if u is not None:
            u.grad = threshold.grad.detach().clone()
        pnl = other
    with torch.no_grad():
        norm = float(torch.linalg.vector_norm(flat))
        if not math.isfinite(norm):
            raise FloatingPointError('nonfinite gradient norm')
        flat.mul_(min(1., 79./(norm+7.9e-6)))
        offset = 0
        for p in trainable(net):
            p.grad = flat[offset:offset+p.numel()].reshape(p.shape).to(p)
            offset += p.numel()
        err = -pnl
        mse = err.square().mean()
        if not bool(torch.isfinite(mse)):
            raise FloatingPointError('nonfinite loss')
        stats = dict(mse=float(mse), grad_norm=norm, wide=wide)
        if u is None:
            stats.update(loss=float(mse))
        else:
            gap = err-u
            ru = u+100.*gap.relu().mean()
            stats.update(loss=float(mse+(m.lam * 7.9 / 3.49)*ru), ru99=float(ru),
                         tail_fraction=float((gap > 0).double().mean()))
        if not math.isfinite(stats['loss']):
            raise FloatingPointError('nonfinite objective')
    return stats


def save_pt(path, state):
    atomic(path, lambda f: torch.save(state, f))


def load_pt(file):
    return torch.load(file, map_location='cpu', weights_only=True)


def finite_state(opt):
    tensors = [p for group in opt.param_groups for p in group['params']]
    for state in opt.state.values():
        tensors.extend([state['exp_avg'], state['exp_avg_sq']])
    return bool(torch.stack([torch.isfinite(t).all() for t in tensors]).all())


class Trainer:
    """앵커 한 개 또는 잔차망 한 개의 최적화와 재개를 관리한다."""

    def __init__(self, m, c, net, premium, folder, ident, callback):
        self.market, self.contract, self.net = m, c, net
        self.job, self.device, self.callback = folder.name, m.device, callback
        self.folder, self.ident = folder, ident
        self.is_anchor = net.kind == "anchor"
        self.seed = ident["seed"]
        self.premium = premium
        self.stream = 'mv-anchor-train' if self.is_anchor else 'train'
        self.opts = ident["options"]
        self.rows = self.opts["batch_paths"]
        self.paths = self.opts["validation_paths"]
        self.updates = self.opts["max_updates"]
        device = self.device
        self.u = None
        # 앵커는 비용 없는 MSE 문제다. 잔차망에서만 99% 꼬리손실을 함께 최소화한다.
        # u의 단위는 금액이므로 망 가중치와 학습률을 다르게 설정한다.
        groups = [dict(params=trainable(self.net), lr=5.e-4 if self.is_anchor else 3.e-4)]
        if not self.is_anchor:
            self.u = torch.nn.Parameter(torch.zeros((), device=device, dtype=torch.float64))
            groups.append(dict(params=[self.u], lr=.03))
        self.opt = torch.optim.Adam(groups, eps=7.9e-8)
        self.tick = time.monotonic()
        self.elapsed = 0.
        self.k = 0
        self.steps = 0
        self.monitor = {}
        self.stats = {}
        self.history = []
        self.best = None
        self.reason = None
        self.rollbacks = 0
        self.wide_steps = 0
        self.lr_drops = 0
        self.cuda = torch.device(device).type == 'cuda'
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(device)

    def due(self, k):
        """표준 검증 주기는 처음 1000회까지 100개, 이후 250개 업데이트다."""
        interval = self.opts['validate_every'] or (100 if k <= self.opts['min_updates'] else 250)
        return k == self.updates or k % interval == 0

    def seconds(self):
        return self.elapsed+time.monotonic()-self.tick

    def state(self):
        return dict(model=self.net.state_dict(), optimizer=self.opt.state_dict(),
                    u=None if self.u is None else float(self.u.detach()), lineage_steps=self.steps)

    def restore(self, saved):
        self.net.load_state_dict(saved['model'], strict=True)
        self.opt.load_state_dict(saved['optimizer'])
        if self.u is not None:
            with torch.no_grad():
                self.u.fill_(saved['u'])
        self.steps = saved['lineage_steps']

    def best_state(self):
        check(self.best is not None, 'missing best checkpoint')
        saved = load_pt(io.BytesIO(self.best))
        check(saved['identity'] == self.ident and saved['best_step'] == self.monitor['best_step']
              and saved['best_score'] == self.monitor['best_score'], 'wrong best checkpoint')
        return saved

    def checkpoint(self):
        # 최적 가중치도 재개 파일에 넣어 저장 도중 중단돼도 같은 시점으로 복구한다.
        saved = dict(identity=self.ident, current=self.state(), attempts=self.k,
                     seconds=self.seconds(), stats=self.stats, monitor=self.monitor,
                     best_bytes=self.best, rollbacks=self.rollbacks, wide_steps=self.wide_steps,
                     lr_drops=self.lr_drops, reason=self.reason, history=self.history)
        save_pt(self.folder/'resume.pt', saved)
        save_json(self.folder/'history.json', self.history)

    def notify(self, phase='train', n=0, write=True):
        elapsed = self.seconds()
        data = dict(issue=self.job, step=self.k, total=self.updates, seconds=elapsed,
                    eval_step=n, eval_total=self.paths if phase == 'validation' else 0)
        if write:
            row = dict(**data, phase=phase, updated=time.time(), attempts=self.k,
                       rate=self.k/max(elapsed, 1.e-9), chunk=self.rows, reason=self.reason,
                       lr=self.opt.param_groups[0]['lr'], lr_drops=self.lr_drops,
                       u=None if self.u is None else float(self.u.detach()),
                       recoveries=self.rollbacks+self.wide_steps, rollbacks=self.rollbacks,
                       peak=torch.cuda.max_memory_allocated(self.device)/2**30 if self.cuda else 0.,
                       **self.stats, **self.monitor)
            save_json(self.folder/'progress.json', row)
        self.callback(phase, **data)

    def reduce_lr(self, old_lrs):
        for group, prior in zip(self.opt.param_groups, old_lrs):
            group['lr'] = prior*LR_FACTOR
        self.lr_drops += 1

    def rollback(self, message):
        """큰 수치 이상이 반복되면 최적 가중치와 Adam을 함께 복구하고 학습률을 낮춘다."""
        if self.best is None or self.rollbacks >= MAX_ROLLBACKS:
            raise FloatingPointError('cannot continue after '+message)
        rates = [group['lr'] for group in self.opt.param_groups]
        self.restore(self.best_state())
        self.reduce_lr(rates)
        # 직전 최적 상태를 복원하더라도 난수 묶음 번호 k는 되돌리지 않는다.
        self.rollbacks += 1
        self.monitor['severe'] = 0
        self.history.append(dict(step=self.k, rollback=message, restored=self.monitor['best_step']))

    def validate(self):
        row = validate(self.market, self.contract, self.net, self.device, self.premium,
                       self.is_anchor, lambda n: self.notify('validation', n), self.paths, self.rows,
                       seed=self.opts.get("validation_seed", 42))
        score = row['objective']
        improved = observe(self.monitor, score, self.k)
        self.monitor['validation_metrics'] = row
        self.monitor['validation_step'] = self.k
        self.history.append(dict(step=self.k, metrics=row, lr=self.opt.param_groups[0]['lr'],
                                 patience=self.monitor['patience'], best=improved))
        if improved:
            stream = io.BytesIO()
            torch.save(dict(identity=self.ident, best_step=self.k, best_score=score,
                            validation_metrics=row, **self.state()), stream)
            self.best = stream.getvalue()
            atomic(self.folder/'best.pt', lambda f: f.write(self.best))
        if self.k >= self.opts['min_updates'] and self.monitor['patience'] >= self.opts['patience']:
            self.reason = 'early_stop'
        elif self.monitor['severe'] >= 2:
            self.rollback('repeated severe validation deterioration')
        elif self.monitor['patience'] == REDUCE_AFTER:
            self.reduce_lr([group['lr'] for group in self.opt.param_groups])

    def prepare(self):
        resume = self.folder/'resume.pt'
        if resume.exists():
            saved = load_pt(resume)
            check(saved['identity'] == self.ident and 0 <= saved['attempts'] <= self.updates,
                  'resume identity or budget mismatch')
            self.k, self.elapsed = saved['attempts'], saved['seconds']
            self.restore(saved['current'])
            self.best = saved['best_bytes']
            for field in ('stats', 'monitor', 'rollbacks', 'wide_steps', 'lr_drops', 'reason', 'history'):
                setattr(self, field, saved[field])
            self.best_state()
            atomic(self.folder/'best.pt', lambda f: f.write(self.best))
            check(finite_state(self.opt), 'invalid resume weights')
        else:
            if self.u is not None:
                self.net.eval()
                with torch.no_grad():
                    # 학습 첫 묶음의 손실 분위수로 u를 초기화한다. 별도 시험 표본은 사용하지 않는다.
                    bank = torch.from_numpy(shocks(self.market, self.rows, self.stream, 0, seed=self.seed)).to(self.device)
                    first = batch(self.market, self.contract, self.net, bank, self.premium)
                    self.u.copy_(torch.quantile(-first['discounted_pnl'].double(), .99))
                    del first, bank
            check(finite_state(self.opt), 'invalid initialization')
            self.validate()
            self.checkpoint()
        self.notify()

    def update(self, z):
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        self.stats = gradient(self.market, self.contract, self.net, z, self.premium, self.u)
        self.wide_steps += int(self.stats['wide'])
        self.opt.step()
        self.steps += 1
        if not finite_state(self.opt):
            raise FloatingPointError('invalid Adam state')
        if self.due(self.k):
            self.validate()

    def run(self):
        self.prepare()
        # 현재 업데이트를 계산하는 동안 CPU에서 다음 묶음을 준비한다.
        with ThreadPoolExecutor(max_workers=1) as pool:
            if self.k < self.updates and not self.reason:
                pending = pool.submit(shocks, self.market, self.rows, self.stream, self.k, seed=self.seed)
            while self.k < self.updates and not self.reason:
                bank = torch.from_numpy(pending.result()).to(self.device)
                self.k += 1
                if self.k < self.updates:
                    pending = pool.submit(shocks, self.market, self.rows, self.stream, self.k, seed=self.seed)
                save = self.k == 1 or self.k % 25 == 0 or self.due(self.k)
                try:
                    self.update(bank)
                except FloatingPointError as exc:
                    self.rollback(str(exc))
                    save = True
                del bank
                if not self.reason and self.k == self.updates:
                    self.reason = 'budget'
                if save:
                    self.checkpoint()
                    self.notify()
                elif self.k % 5 == 0:
                    self.notify(write=False)
        return self.publish()

    def publish(self):
        """예산을 소진한 시점과 무관하게 검증 목적값이 가장 낮았던 시점을 공개한다."""
        saved = self.best_state()
        best = saved['best_step']
        record = dict(identity=self.ident, best_step=best, attempts=self.k, completed=best,
                      reason=self.reason, best_score=saved['best_score'], u=saved['u'],
                      lineage_steps=saved['lineage_steps'], seconds=self.seconds(),
                      recoveries=self.rollbacks+self.wide_steps, rollbacks=self.rollbacks,
                      paths_per_update=self.rows, validation_metrics=saved['validation_metrics'])
        weights = self.folder/'weights.pt'
        save_pt(weights, dict(model=saved['model'], **record))
        record['parent_sha'] = sha(weights)
        save_json(self.folder/'validation.json',
                  dict(identity=self.ident, parent_sha=record['parent_sha'], best_step=best,
                       metrics=record['validation_metrics'], stream=EARLY_STREAM))
        save_json(self.folder/'trained.json', record)
        return record



STREAMS = {"u": "ens8-proposal-v1", "gate_u": "ens8-gate-v1"}


def _paths(n):
    check(type(n) is int and n > 0 and n % 2 == 0, "경로 수를 양의 짝수로 지정하세요.")


def _quantile(pnl):
    """손실을 오름차순으로 정렬했을 때 ceil(0.99 * n)번째 값이다."""
    check(pnl.ndim == 1 and np.isfinite(pnl).all(), "임계값 추정 경로를 확인하세요.")
    k = (99 * len(pnl) + 99) // 100 - 1
    return float(np.partition(-pnl, k)[k])


@torch.no_grad()
def calibrate(m, c, net, premium, calibration_paths=65536, batch_paths=8192,
              *, output=None, callback=None, seed=42):
    """학습한 잔차망 각각의 u를 평균하지 않는다. 앙상블이 낸 실제 손실을 새로 모은다.

    후보 제안용 u와 독립 승인용 gate_u는 별도의 대칭 난수 묶음으로 계산한다.
    경로를 나누어 계산하더라도 분위수는 묶음 전체에 대해 한 번만 산출한다.
    """
    _paths(calibration_paths)
    _paths(batch_paths)
    check(m.as_of_day == 0, "임계값은 발행 당시 시장에서만 추정합니다.")
    net.eval()
    thresholds = {}
    for name, stream in STREAMS.items():
        parts = []
        for start in range(0, calibration_paths, batch_paths):
            n = min(batch_paths, calibration_paths - start)
            z = torch.from_numpy(shocks(m, n, stream, start, seed=seed)).to(m.device)
            pnl = batch(m, c, net, z, premium)["discounted_pnl"]
            parts.append(pnl.cpu().double().numpy())
            del z, pnl
            if callback:
                callback(name, issue=c.issue, step=start+n, total=calibration_paths)
        pnl = np.concatenate(parts)
        thresholds[name] = _quantile(pnl)
        if output is not None:
            atomic(Path(output)/(name+".npy"), lambda f: np.save(f, pnl, allow_pickle=False))
    return thresholds["u"], thresholds["gate_u"]


def _market_id(m, c):
    """계약, 시장 경로 생성 규칙, 거래 조건이 다르면 체크포인트 재사용을 막는다."""
    data = dict(version="weighted-v1", market=m.snapshot, contract=c.terms,
                issue=c.issue, cap=m.cap.tolist(), fee=m.fee.tolist(), lam=m.lam)
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _build(m, c, folder, config, *, train=False, callback=None):
    """앵커 → 각 시드 학습 → 공통 앵커 일치 검증 → 하나의 동결 부모 순서다."""
    opts, premium = config["options"], config["premium"]
    anchor = None
    heads, hashes = [], {}
    for name, seed in [("anchor", opts.get("anchor_seed", 42))] + [("r"+str(k), k) for k in opts["seeds"]]:
        kind = "anchor" if anchor is None else "res"
        ident = dict(config, seed=seed, kind=kind, anchor_sha=hashes.get("anchor"))
        path = folder / name
        pt = path / "weights.pt"
        network = Policy(kind, None if anchor is None else m.cap, anchor, seed,
                         dim=m.dim, lz_dim=c.lz_dim).to(m.device)
        if train and not (path / "trained.json").exists():
            path.mkdir(exist_ok=True)
            Trainer(m, c, network, premium, path, ident, callback).run()
        meta = read(path / "trained.json")
        digest = sha(pt)
        check(meta["identity"] == ident and digest == meta["parent_sha"],
              f"{name}의 학습 조건 또는 가중치 파일이 다릅니다.")
        weights = load_pt(pt)
        check(weights["identity"] == ident and weights["best_step"] == meta["best_step"]
              and weights["best_score"] == meta["best_score"] and weights["u"] == meta["u"],
              f"{name}의 최적 검증 시점이 다릅니다.")
        if anchor is not None:
            check(all(torch.equal(v.cpu(), weights["model"]["anchor."+key])
                      for key, v in anchor.state_dict().items()), "공통 앵커가 일치하지 않습니다.")
        network.load_state_dict(weights["model"], strict=True)
        network.eval().requires_grad_(False)
        hashes[name] = digest
        if anchor is None:
            anchor = network
        else:
            heads.append(network.net)
    return Ensemble(anchor, heads, cap=m.cap).to(m.device), hashes


def load(m, c, output):
    """동일 계약·발행 시장으로만 저장된 앙상블과 두 교정 임계값을 복원한다.

    최초 복원 후 관측일에 새 시장 전망을 적용할 때는 기존 부모를 그대로 사용하고
    그 날짜 이후에만 새 시장을 넘긴다. 이후 시세를 학습 데이터에 넣지 않는다.
    """
    folder = Path(output)
    config = read(folder/"training.json")
    check(config["market_id"] == _market_id(m, c), "발행 시장 또는 계약이 다릅니다.")
    net, hashes = _build(m, c, folder, config)
    table = read(folder/"thresholds.json")
    check(table["config"] == config and table["members"] == hashes and table["streams"] == STREAMS,
          "교정에 쓰인 시드 앙상블이 다릅니다.")
    for name in STREAMS:
        path = folder / (name+".npy")
        check(sha(path) == table[name+"_sha"], "교정 원장 파일이 변경되었습니다.")
        pnl = np.load(path, allow_pickle=False)
        check(len(pnl) == config["options"]["calibration_paths"]
              and _quantile(pnl) == table[name], "교정 임계값이 일치하지 않습니다.")
    return net, table["u"], table["gate_u"]


def fit(m, c, premium, output, *, batch_paths=8192, validation_paths=65536, max_updates=10000,
        seeds=(42, 43, 44, 45, 46), patience=PATIENCE, calibration_paths=65536,
        min_updates=MIN_UPDATES, validate_every=None, callback=None,
        anchor_seed=42, validation_seed=42, calibration_seed=42):
    """한 계약에 대해 앵커와 시드별 잔차망을 순서대로 학습하고 (부모, u, gate_u)를 반환한다.

    같은 설정과 경로로 다시 호출하면 마지막 저장 지점에서 이어서 실행한다.
    조기 종료에는 별도 검증 집합을 사용한다. 출력 폴더에는 학습 조건, 시드별
    최적 가중치, 검증 이력, 재개 파일, 두 교정 임계값의 원자료가 남는다.
    실습용 최소 호출 예시는 다음과 같다.

        net, u, gate_u = fit(m, c, premium, "runs/demo", batch_paths=32,
            validation_paths=64, calibration_paths=64, max_updates=2,
            seeds=(42, 43), validate_every=1)

    callback은 선택 사항이다. callback(phase, **info)의 info에는 현재 단계의
    issue(작업 이름), step(진행 수), total(예산)이 포함된다.
    새 계약에서는 앵커·독립 검증·임계값 시드도 별도로 지정할 수 있다.
    기본값은 기존 실험의 체크포인트와 동일한 학습 조건을 유지한다.
    """
    for n in (batch_paths, validation_paths, calibration_paths):
        _paths(n)
    check(all(type(k) is int and k > 0 for k in (max_updates, patience))
          and type(min_updates) is int and min_updates >= 0
          and (validate_every is None or (type(validate_every) is int and validate_every > 0)),
          "학습 예산과 검증 간격을 확인하세요.")
    seeds = list(seeds)
    check(seeds and all(type(k) is int and 0 <= k < 2**63 for k in seeds)
          and len(set(seeds)) == len(seeds), "서로 다른 정수 시드가 필요합니다.")
    check(m.as_of_day == 0, "발행일 이후의 전망을 학습에 사용할 수 없습니다.")
    premium = float(premium)
    check(math.isfinite(premium) and premium >= 0., "액면 100당 발행가를 입력하세요.")
    opts = dict(batch_paths=batch_paths, validation_paths=validation_paths,
                calibration_paths=calibration_paths, max_updates=max_updates,
                min_updates=min_updates, patience=patience, validate_every=validate_every,
                seeds=seeds)
    for key, seed in (("anchor_seed", anchor_seed), ("validation_seed", validation_seed),
                      ("calibration_seed", calibration_seed)):
        check(type(seed) is int and 0 <= seed < 2**63, f"{key} 범위를 확인하세요.")
        if seed != 42:
            opts[key] = seed
    config = dict(market_id=_market_id(m, c), issue=c.issue, premium=premium, options=opts)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder/"fit.lock"), timeout=1):
        spec = folder/"training.json"
        if spec.exists():
            check(read(spec) == config, "다른 학습 조건에는 새 출력 폴더를 지정하세요.")
        else:
            check(not any(p.name != "fit.lock" for p in folder.iterdir()),
                  "처음 학습할 때는 빈 전용 출력 폴더를 사용하세요.")
            save_json(spec, config)
        table = folder/"thresholds.json"
        if table.is_file():
            return load(m, c, folder)
        report = callback if callback is not None else lambda phase, **info: None
        net, hashes = _build(m, c, folder, config, train=True, callback=report)
        u, gate = calibrate(m, c, net, premium, calibration_paths, batch_paths,
                            output=folder, callback=report, seed=calibration_seed)
        save_json(table, dict(config=config, members=hashes, streams=STREAMS, u=u, gate_u=gate,
                              u_sha=sha(folder/"u.npy"), gate_u_sha=sha(folder/"gate_u.npy")))
        return net, u, gate
