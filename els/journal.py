"""긴 Weighted 묶음에서 이미 내린 주문을 재생한다. 자산·현금은 매번 원장으로 재계산한다."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .metrics import atomic


class OrderJournal:
    """8거래일마다 완성된 주문을 한 파일로 교체한다. 마지막 미저장 구간만 다시 탐색한다.

    경로 순서, 가격, 보유량, 현금, KI 및 리자드 상태를 확인한 뒤에만 주문을 복원한다.
    입력이나 계약이 바뀌면 과거 주문을 새 모형에 섞지 않는다.
    """

    interval = 8

    def __init__(self, policy, directory, identity):
        self.policy = policy
        self.folder = Path(directory)
        self.key = str(identity)
        self.decisions = self.count = 0
        self.pending = []
        self.replay = []
        self.part = 0
        self.previous = self.key
        self._read()

    def _read(self):
        # 번호가 비거나 순서가 바뀌면 마지막 정상 지점을 임의로 추정하지 않는다.
        for number, path in enumerate(sorted(self.folder.glob("*.npz"))):
            if path.name != f"{number:06d}.npz":
                raise ValueError("주문 저장 순서가 다릅니다.")
            with np.load(path, allow_pickle=False) as z:
                sizes, states, orders = z["sizes"], z["states"], z["orders"]
                if (not 1 <= len(sizes) <= self.interval or len(states) != len(sizes)
                        or orders.ndim != 2 or orders.dtype != np.float64
                        or not np.isfinite(orders).all() or int(sizes.sum()) != len(orders)
                        or (sizes <= 0).any() or str(z["previous"]) != self.previous):
                    raise ValueError("저장된 주문과 실행 조건을 확인하세요.")
                pos = 0
                for size, state in zip(sizes, states):
                    self.replay.append((str(state), orders[pos:pos+size]))
                    pos += size
                self.previous = str(z["digest"])
                if self.previous != self._digest(str(z["previous"]), sizes, states, orders):
                    raise ValueError("저장된 교정 주문의 지문이 다릅니다.")
            self.part += 1

    @staticmethod
    def _digest(previous, sizes, states, orders):
        h = sha256(previous.encode())
        for x in (sizes, states, orders):
            h.update(x.tobytes())
        return h.hexdigest()

    def _flush(self):
        if not self.pending:
            return
        sizes = np.array([len(q) for _, q in self.pending], dtype=np.int64)
        states = np.array([key for key, _ in self.pending])
        orders = np.concatenate([q for _, q in self.pending])
        digest = self._digest(self.previous, sizes, states, orders)
        path = self.folder / f"{self.part:06d}.npz"
        atomic(path, lambda f: np.savez(f, previous=self.previous, digest=digest,
                                        sizes=sizes, states=states, orders=orders))
        self.previous = digest
        self.pending.clear()
        self.part += 1

    def act(self, day, spot, hit, elig, inventory, sleeves=None, *, cash):
        h = sha256(f"{self.key}/{self.count}/{day}".encode())
        for x in (spot, hit, elig, inventory, cash):
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        state = h.hexdigest()
        if self.count < len(self.replay):
            expected, saved = self.replay[self.count]
            if expected != state or saved.shape != tuple(inventory.shape):
                raise ValueError(f"거래일 {day}의 계정 또는 경로가 저장 상태와 다릅니다.")
            target = torch.as_tensor(saved, device=inventory.device)
        else:
            target, _ = self.policy.act(day, spot, hit, elig, inventory, sleeves, cash=cash)
            self.pending.append((state, target.detach().cpu().numpy().copy()))
            if len(self.pending) == self.interval:
                self._flush()
        self.count += 1
        self.decisions += len(target)
        return target, None

    def finish(self):
        if self.count < len(self.replay):
            raise ValueError("저장된 주문에 미처리 거래일이 남았습니다.")
        self._flush()
