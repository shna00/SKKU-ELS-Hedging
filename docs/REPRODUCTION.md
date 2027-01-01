# 대표상품 8종의 발표 수치 재현

[새 상품을 새 난수로 학습하기](NEW_PRODUCT.md) · [세 표본별 표와 그림](../results/reference/README.md) · [경로별 손익](../results/samples/paths.csv) · [전 전략 지표](../results/samples/strategies.csv)

**발표 수치와 그림만 필요하다면** ZIP을 풀고 [누적 2,000경로 화면](../results/reference/combined/index.html)을 브라우저에서 여세요. 이미 포함된 손익 원장으로 표와 그림을 다시 만드는 경우에는 아래 명령 하나만 실행합니다. 추가 학습이나 교정 후보 탐색은 없습니다.

~~~console
python -B -m els.report --output runs/reference_report
~~~

`runs/reference_report/` 폴더 안에서 `index.html`은 기존 1,000경로, `repeat/index.html`은 추가 1,000경로, `combined/index.html`은 누적 2,000경로의 결과입니다. 각 폴더의 `summary.csv`에서 상품별 지표를, `aggregate.csv`에서 평균과 통합 지표를 확인하세요.

| 원하는 검증 | 실행 위치 | 새로 계산하는 범위 |
|---|---|---|
| 동결된 부모의 성과 검산 | 2절 `parents` | 기존 가중치와 지정 난수로 부모 전략 다시 평가 |
| 교정 주문에 따른 손익 검산 | 2절 `verified` | 보관 주문으로 체결·비용·지급 원장을 다시 결산 |
| 교정 주문을 다시 탐색 | 3절 `full` | 계산 시간이 긴 조건부 미래 시나리오까지 재생성 |
| 새 계약의 학습·교정·보고서 | [신규 계약 단계별 실행](STAGES.md) | 별도 실행 폴더에서 새로 계산 |

## 1. 발표 때 쓴 표본 찾기

ZIP을 모두 풀고 **START_HERE.html**을 여세요. 발표표의 누적은 각 계약에 대해 같은 가중치와 같은 교정 기준을 고정하고 두 번 평가한 결과입니다. 시장 시나리오는 모의경로입니다. 추가 평가에 맞춰 모델을 다시 선택하지 않았습니다.

|화면|발표 원자료 표기|외부 난수|각 상품의 CSV combined_id|상품당 CVaR99의 손실 경로 수|
|---|---|---|---:|---:|
|기존 original|prev|[final.npy](../reference/final.npy)|0–999|10|
|추가 repeat|final|[repeat/final.npy](../reference/repeat/final.npy)|1,000–1,999|10|
|누적 combined|combined|두 표본을 순서대로 연결|0–1,999|20|

**같은 상품에서도 표본별 path_id는 0부터 다시 시작합니다.** 예를 들어 추가 표본 0번은 누적 1,000번입니다. 키는 (issue, sample, path_id) 또는 (issue, combined_id)입니다. 발표 자료의 final이 추가라는 점에 유의하세요. 파일명 final.npy는 두 폴더 모두 동일합니다.

- 기존 표본은 ens8-final-v1, PCG64 시드 1118024626175382057입니다.
- 추가 표본은 ens8-repeat-final-v2, PCG64 시드 229250248468486840입니다.
- 두 파일은 각각 float64 [1000, 778, 3] 표준정규 충격입니다. 각 회차에서 500개를 생성하고 z, −z 순서로 배치했습니다. 상품과 전략은 회차 내에서 같은 충격을 공유하며, 각 발행일의 금리·배당·변동성·상관·거래 달력으로 변환됩니다. 16,000행은 독립 시장 충격 16,000개를 뜻하지 않습니다.
- 계약과 시장은 reference/issuance.json, 초기 자본은 reference/prices.json, 가중치와 검증 임계값은 checkpoints/회차/에 한 벌만 있습니다. 추가 회차는 reference/repeat/에 상환 검증 파일 8개와 ledger/ 아래 72개 원장 및 주문 기록을 둡니다.
- paths.csv의 none은 무헤지, a48은 한도 ±48 앵커, r42~r46은 단일 잔차망, ens는 5시드 부모, weighted는 교정 전략입니다. 수치는 발행일 기준 **할인 손익**입니다. 손실은 이 값의 반대 부호입니다. 조기상환 이후에는 재거래하지 않습니다.

**추가 1,000경로의 일별 시세가 바로 필요한 경우** [상품별 가격 파일 8개](../reference/repeat/markets/)를 사용하세요. 예를 들어 아래 Python 예제의 파일명을 `reference/repeat/markets/11690_repeat.npz`로 바꾸면 경로 재생성 없이 열립니다. spot은 시작값을 100으로 맞춘 가격입니다. 초기 100을 포함해 만기 관측일까지 보존하며, 상환 이후의 시장 가격은 해당 상품 손익에 쓰지 않습니다.

## 2. 기업 PC에서 확인할 순서

[설치 안내](INSTALL.md)를 따라 저장소 최상위 폴더에서 실행하세요. 첫 명령은 Python 표준 라이브러리만 사용합니다. ZIP 안에서 파일 하나만 꺼내 실행하면 안 됩니다.

~~~console
python -B scripts/check_delivery.py
python -B -m scripts.rebuild_samples --output runs/samples --export-markets
python -B -m scripts.reproduce parents --sample both --device cpu --threads 2 --output runs/check
python -B -m scripts.reproduce verified --sample both --device cpu --threads 2 --output runs/check
~~~

1. 배포 지문과 두 표본 원장, 상환 사건, 부모와 임계값 연결, 보고서 지표를 검사합니다.
2. 외부 난수 두 벌을 시드에서 재생성하고 일치 여부와 중복 여부를 검사합니다. 모의 시세와 상환 시점의 worst-of, 지급 현가와 무헤지 손익을 검산합니다. 저장한 전략 원장에서 runs/samples/paths.csv 16,000행, strategies.csv 216행 및 audit.json을 만듭니다. 일별 시세 저장이 필요 없으면 --export-markets를 생략하세요.
3. parents는 실제 가중치로 무헤지·앵커·개별 5시드·앙상블을 각각 계산합니다. 기존 runs/check/parents.json과 추가 runs/check/repeat/parents.json에 각각 64건이 남습니다.
4. verified는 저장한 주문과 복원한 말단 주문을 사용합니다. 시세, 보유량, 현금계정, 배당, 수수료, 상환·청산을 순서대로 다시 계산합니다. runs/check/verified.json과 runs/check/repeat/verified.json에 각각 8건이 남습니다. 각 항목의 passed와 events_equal이 true인지 확인하세요. 이 과정에서 교정 후보를 다시 탐색하지 않습니다.

각각 --sample original, --sample repeat로 나눌 수 있습니다. 생략 시 과거 명령과 같이 original만 처리합니다. --issue 11690을 붙이면 한 상품만 확인합니다. 가격 행렬은 runs/samples/markets/11690_repeat.npz처럼 저장됩니다. spot의 축은 경로·날짜·자산 순서이며 발행일 가격은 100입니다. dates와 asset_order를 같이 확인하세요. 약관상 최초기준가와 발행일 종가는 다를 수 있습니다. redemption_day는 결제일이 아니라 상환이 결정된 관측일의 위치입니다.

~~~python
import numpy as np
from els import reference as ref

with np.load("runs/samples/markets/11690_repeat.npz", allow_pickle=False) as z:
    j = 0
    end = int(z["redemption_day"][j])
    print(z["asset_order"], z["dates"][end], z["spot"][j, end])
    print(z["spot"][j, :end + 1])  # 상환일까지의 가격만 확인

for key in ("original", "repeat", "combined"):
    x = ref.ledger("11690", "weighted", key)["discounted_pnl"]
    print(key, len(x), np.mean(x**2), np.sort(-x)[-len(x)//100:].mean())
~~~

## 3. 교정 후보까지 새로 탐색하기

교정 후보를 새로 산출할 필요가 있을 때만 실행합니다. 아래 명령은 11690회 한 상품에 대해 기존·추가 각 1,000경로를 계산합니다. 부모를 다시 학습하지 않습니다.

~~~console
python -B -m scripts.reproduce full --sample both --issue 11690 --device cuda:0 --output runs/full_check
~~~

**중단 후 재개**는 같은 명령에 `--resume`을 추가합니다. Ctrl+C를 누르고 실행이 종료된 후 상품·표본·장치·출력 위치를 유지한 상태에서 실행하세요.

~~~console
python -B -m scripts.reproduce full --sample both --issue 11690 --device cuda:0 --output runs/full_check --resume
~~~

- 1,000경로를 16경로씩 63개 묶음으로 계산합니다. 완료된 묶음은 지문을 검사하고, 진행 중인 묶음은 저장된 교정 주문을 사용해 이어갑니다. 재개하려면 `full_blocks/`를 포함한 출력 폴더를 그대로 보관하세요. 재개할 때 장치, PyTorch 버전, CPU 스레드 수와 평가 조건이 일치해야 합니다.
- 기존 표본의 결과는 `runs/full_check/full.json`, 추가 표본은 `runs/full_check/repeat/full.json`에서 확인합니다. 8종 전부를 계산하려면 `--issue 11690`을 생략합니다. 별도 실행에는 새 출력 폴더를 지정하세요.
- 과거의 `scripts.reproduce resume`은 배포 주문 중 빠진 마지막 구간을 복원하는 진단 명령입니다. 중단된 전량 재탐색에는 `scripts.reproduce full … --resume`을 사용합니다. 신규 계약의 `scripts.pipeline resume --run …`은 [별도 절차](STAGES.md)를 따릅니다.

추가 1,000경로만 확인하는 기존 명령도 사용할 수 있습니다.

~~~console
python -B -m scripts.reproduce full --sample repeat --issue 11690 --device cuda:0 --output runs/full_repeat_check
~~~

`full`은 배포본의 교정 주문을 답으로 쓰지 않습니다. 기존 묶음 크기와 조건부 난수 규칙을 적용해 거래 시점마다 8,192경로로 후보를 만들고, 검사할 후보가 있으면 별도의 8,192경로로 판정합니다. `grouped`는 저장 주문이 없는 말단만 재계산하는 진단용입니다. 검증에 사용한 장치와 GPU 연산 순서에 따라 경계 근처의 주문 채택이 달라질 수 있습니다. 후보 재탐색의 비트 일치는 보장하지 않습니다.

이번 점검은 두 표본의 전 부모 재평가와 주문 재결산을 실행했습니다. 신규 11690회 54번 묶음은 A6000에서 미기록 끝부분을 재계산해 [원본 코드와 대조](../validation/repeat/block_11690_54.json)했습니다. 전체 후보 재탐색은 수행하지 않았습니다. 허용하는 경로별 최대 절대차는 할인손익과 최대보유량 각각 0.001 미만, 할인수수료 0.0001 미만, 지급액과 상환 worst-of 각각 1e-9 미만입니다. MSE·CVaR99·공동점수 차이는 각각 0.0001 미만이어야 합니다.

## 4. 발표표에서 평균과 통합을 읽는 법

|Weighted BGDH|상품별 MSE 평균|상품별 CVaR99 평균|모든 상품 손실을 합친 CVaR99|
|---|---:|---:|---:|
|기존|5.8089|3.0101|3.7212|
|추가|5.7332|2.4846|3.2664|
|누적|5.7711|2.7521|3.4954|

누적 MSE는 각 상품의 2,000개 손익 제곱을 평균합니다. 누적 상품별 CVaR99는 각 상품의 최악 20개를 다시 선택해 평균합니다. 두 회차의 CVaR99를 평균하면 다른 수치가 나옵니다. 세 번째 지표 열은 16,000행 중 최악 160개를 직접 고릅니다. 계약별 평균은 1단계 기준 7.9와 3.49를 만족하지만, 전체 경로 통합 CVaR99는 3.49를 소폭 초과합니다. 모든 개별 계약이 목표에 도달했다는 뜻도 아닙니다.

[발표 원본 지표 72행](../results/samples/presentation/metrics.csv)과 [그림용 경로 16,000행](../results/samples/presentation/pnl.csv)의 대조 결과는 [검산 기록](../validation/repeat/presentation.json)에 있습니다. 과거 릴리스의 정적 첨부 파일 대신 이 버전의 세 표본별 보고서를 사용하세요.
