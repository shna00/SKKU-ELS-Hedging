"""연구 코드와 동일한 가중치 초깃값을 만드는 작은 신경망 생성기.

재현 기준은 2026-12-24 `legacy.py`의 `_network`이다. 이전 연구용 상품별
정책은 가져오지 않는다. 네트워크 구성 중 외부 호출자의 CPU 난수 상태도 보존한다.
"""
import torch
from torch import nn


def _network(inputs, outputs, width, depth, seed):
    """은닉층은 SiLU, 마지막 층은 선형인 MLP를 float32로 초기화한다."""
    if min(width, depth) < 1:
        raise ValueError("Width and depth must be positive")
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator().manual_seed(seed)
        # 입력 시드를 곧바로 쓰지 않고 연구 코드의 두 단계 초기화 순서를 지킨다.
        torch.random.default_generator.manual_seed(
            int(torch.randint(0, 2**31 - 1, (1,), generator=generator))
        )
        layers = []
        for _ in range(depth):
            layers.extend([nn.Linear(inputs, width), nn.SiLU()])
            inputs = width
        layers.append(nn.Linear(inputs, outputs))
        net = nn.Sequential(*layers)
        for layer in net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        return net.float()
