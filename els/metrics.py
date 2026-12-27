"""Atomic experiment records and paired, present-value risk metrics."""
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

VERSION = "real-four-3y-case2-v1"

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
        for attempt in range(8):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(.025 * (attempt + 1))
    finally:
        if os.path.exists(name):
            os.unlink(name)


def save_json(path, value):
    atomic(path, lambda f: f.write((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()))


def seed_for(*labels):
    text = "|".join(map(str, (VERSION,) + labels))
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16)


def risk(pnl, gamma):
    logits = -gamma * np.asarray(pnl)
    peak = np.max(logits, axis=-1, keepdims=True)
    return (peak[..., 0] + np.log(np.exp(logits - peak).mean(axis=-1))) / gamma


def tail_mean(losses, fraction):
    count = round(len(losses) * fraction, 10)
    k = int(count)
    total = losses[:k].sum()
    if k < len(losses):
        total += (count-k) * losses[k]
    return float(total / count)


def metrics(book, gamma):
    x = book["discounted_pnl"]
    if not len(x) or any(not np.isfinite(v).all() for v in book.values()):
        raise ValueError("Incomplete or nonfinite ledger")
    losses = np.sort(-x)[::-1]
    return dict(paths=len(x), rho=float(risk(x, gamma)), mean=float(x.mean()),
                std=float(x.std(ddof=1)) if len(x)>1 else 0., mse=float(np.square(x).mean()),
                he_cvar95=tail_mean(losses, .05), he_cvar99=tail_mean(losses, .01),
                avg_fees=float(book["discounted_fees"].mean()), turnover=float(book["turnover"].mean()),
                max_holding=float(book["max_holding"].max()))


def paired(book, reference, gamma):
    for k in ("path_id", "redemption_day", "redemption_worst", "event_code", "payout", "ki_hit"):
        if not np.allclose(book[k], reference[k], rtol=1e-11, atol=2e-10):
            raise ValueError(f"Contract or outer-path mismatch in {k}")
    x, y = book["discounted_pnl"], reference["discounted_pnl"]
    if len(x) % 2:
        raise ValueError("Antithetic pairs required")
    rng = np.random.default_rng(seed_for("bootstrap"))
    draws = []
    for _ in range(20):
        left = 2 * rng.integers(len(x)//2, size=(50, len(x)//2))
        rows = np.stack((left, left+1), axis=-1).reshape(50, -1)
        draws.extend(risk(y[rows], gamma)-risk(x[rows], gamma))
    return dict(delta_rho=float(risk(y, gamma)-risk(x, gamma)),
                ci95=np.quantile(draws, [.025, .975]).tolist(),
                delta_mean=float((x-y).mean()), pairs=len(x)//2)


