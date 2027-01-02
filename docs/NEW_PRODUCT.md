# 새 계약 한 건을 처음부터 학습하고 평가하기

**지울 파일은 없습니다.** 계약과 발행 시점의 시장 정보를 YAML 한 파일에 작성하세요. 처음에는 아직 없는 폴더를 정하고, 이후 교정·집계·시각화·복구에는 같은 `--run` 폴더를 사용합니다. `--seed`를 생략하면 새 실험을 만들 때 마스터 시드를 한 번 뽑아 기록합니다. 사전에 산출한 프리미엄이나 훈련된 앵커, 잔차망, 교정 임계값을 준비할 필요가 없습니다.

| 하려는 일 | 실행 방법 | 결과가 의미하는 것 |
|---|---|---|
| 발표에 나온 대표상품의 수치를 확인 | [저장소 안내](../README.md)의 대표상품 재현 절차 | 동결한 8개 계약, 기존 부모와 두 회차의 지정 평가 표본 |
| 새 계약 또는 다른 시장을 시험 | [단계별 실행](STAGES.md) | 새로 가격을 산출하고 모든 망을 학습한 뒤 모의 시장에서 평가한 결과 |

명령은 Linux의 `python3`를 기준으로 설명합니다. 활성화한 가상환경에서 명령 이름이 `python`이면 바꿔 사용하세요. 새 실험에서 같은 상품명을 사용해도 기존 결과를 가져오지 않습니다. 같은 계약이라도 난수·가중치·평가 경로가 달라지므로 발표 수치와 다를 수 있습니다.

## 1. 먼저 짧은 계약으로 연결 확인

[설치 안내](INSTALL.md)에 따라 환경을 준비하고, 환경을 활성화한 터미널에서 `requirements.txt`가 보이는 폴더로 이동합니다. 다음은 CPU용 명령입니다.

~~~console
python3 -B -m scripts.pipeline all examples/two_star.yaml --smoke --run runs/fresh_demo
~~~

`all`은 먼저 `runs/fresh_demo/stage1/index.html`에 무헤지(`none`)와 잔차망 5개를 합친 부모(`ens`)의 성과를 저장합니다. 이어서 교정(`weighted`)을 실행하고 `runs/fresh_demo/report/index.html`에 세 전략의 손익을 함께 표시합니다.

**이 시험은 실행 확인용입니다.** 16경로에서 99% 꼬리손실은 가장 나쁜 한 경로에 좌우됩니다. 4스타 리자드 예제의 입력·결과·일별 헤징도 확인하려면 [새 상품 실행 가이드](QUICKSTART.md)를 따라가세요.

## 2. 내 상품 넣기

`examples/one_star.yaml`, `examples/two_star.yaml`, `examples/four_star.yaml` 중 구조가 가까운 파일을 복사해 `runs/my_product.yaml`로 저장합니다. 다음 사항을 [입력 설명서](INPUTS.md)와 약관에 맞게 수정하세요.

- `product`에 발행일·최초 기준가격·녹인 조건과 각 회차의 평가일·지급일·정규 상환 기준·총 지급액을 기입합니다. 리자드가 있으면 해당 회차의 별도 조건과 지급액도 기입합니다. 예를 들어 액면 100과 쿠폰 2를 합쳐 지급할 때 `amount`는 102입니다.
- `market`의 자산명·발행일 종가·변동성·배당률·상관행렬은 모두 같은 자산 순서를 사용합니다. `zero_curve`에는 만기와 연속복리 제로금리를 입력합니다. 선택 항목 `forecast`는 발행 당시 알 수 있었던 가정만 담습니다.
- `calendar`에서 실제 거래일·자산별 개장 여부·공동 헤지일을 확인합니다. 생략한 교육용 예제는 평일만 사용해 국가별 휴장일을 반영하지 않습니다.
- `trading`에는 편도 비용을 bp 단위로, 한도는 자산별 보유량으로 둡니다. 3bp이면 `3`을 씁니다. 체결 규칙은 관측 당일 종가입니다. `training.lambda`는 잔차망과 교정에서 사용하는 공동 점수의 가중치입니다.
- 지원하지 않는 약관을 생략하면 다른 상품을 평가하게 됩니다. 정상·손실·조기상환·녹인·리자드 경로의 지급일과 지급액을 먼저 검산하세요.

**한 번에 실행하거나 단계별로 실행하는 방법 중 하나를 선택합니다.** 두 방법 모두 새 실험을 만듭니다. CUDA GPU가 없다면 `--device cpu`로 변경할 수 있습니다. 장기 계약에서 정규 계산은 오래 걸립니다.

**한 번에 보고서까지 실행할 때** 아래 명령만 사용하세요.

~~~console
python3 -B -m scripts.pipeline all runs/my_product.yaml --run runs/product_01 --full --device cuda:0
~~~

부모 학습·평가 → 교정 → 집계 → 시각화가 자동으로 이어집니다. 교정 중에는 `stage1/index.html`에서 부모 성과를 먼저 확인할 수 있습니다. 완료 후 `runs/product_01/report/index.html`을 여세요.

장치 하나를 지정하면 학습과 교정에 같은 장치를 씁니다. 교정만 여러 GPU에 나누려면 위 명령에 `--devices cuda:0 cuda:1`을 추가합니다. `--device` 없이 `--devices`만 지정한 경우에는 첫 번째 GPU에서 학습합니다. 평가 경로 수와 묶음 크기 등 계산 옵션은 `all`과 `stage1`에서 동일하게 지정할 수 있습니다. [장치와 계산 설정](STAGES.md)

**부모 평가 후 멈추려면** 위 `all` 대신 아래 `stage1`으로 시작하세요.

~~~console
python3 -B -m scripts.pipeline stage1 runs/my_product.yaml --run runs/product_01 --full --device cuda:0
~~~

`runs/product_01/stage1/summary.csv`와 `stage1/index.html`에서 부모 성과를 먼저 확인하세요. 무헤지·부모 비교만 필요하다면 여기서 마칩니다.

**Stage 2를 시작할 때** 계약과 시드를 다시 입력할 필요가 없습니다. 실행 폴더를 지정하면 저장한 부모 가중치를 불러옵니다. Stage 1과 같은 외부 시험 경로에서 Weighted BGDH만 계산합니다. 기본 장치는 Stage 1에서 기록한 장치입니다.

~~~console
python3 -B -m scripts.pipeline stage2 --run runs/product_01
~~~

**최종 보고서를 만들 때** 아래 명령을 사용합니다. `all` 완료 후에도 보고서 전체 또는 아래의 집계·시각화 중 원하는 부분만 다시 만들 수 있습니다. 저장한 결과를 읽기 때문에 학습과 교정 계산이 다시 시작되지 않습니다.

~~~console
python3 -B -m scripts.pipeline report --run runs/product_01
~~~

수치와 그림을 따로 만들려면 `report` 대신 `aggregate`를 먼저 실행해 표를 확인한 뒤 `plot`으로 시각화하세요.

~~~console
python3 -B -m scripts.pipeline aggregate --run runs/product_01
python3 -B -m scripts.pipeline plot --run runs/product_01
~~~

### 중단한 작업을 마지막 저장 지점에서 계속하려면

실행 터미널에서 **Ctrl+C**를 누른 뒤 종료를 기다리세요. 서버에 다시 접속했다면 처음과 같은 Python 환경을 활성화하고 저장소 폴더로 돌아오세요.

~~~console
python3 -B -m scripts.pipeline status --run runs/product_01
python3 -B -m scripts.pipeline resume --run runs/product_01
~~~

첫 줄로 상태를 확인하고 중단된 경우에만 둘째 줄을 실행합니다. `resume`은 중단한 명령에 따라 다음 범위까지 이어갑니다.

- `all`로 시작했다면 남은 계산을 마치고 보고서까지 만듭니다.
- `stage1`이나 `stage2`를 따로 시작했다면 해당 단계만 마칩니다. 완료한 단계에 따라 다음 명령인 `stage2` 또는 `report`를 직접 실행하세요.
- `report`를 실행했다면 집계와 시각화 중 남은 작업을 마칩니다.

학습은 첫 갱신 후, 통상 25회 갱신마다, 검증 시점 등에 저장합니다. 정규 교정은 기본 16경로 묶음이 끝날 때마다 저장하며 진행 중인 묶음에서도 주문 결정 8회마다 기록합니다. 마지막 기록 이후 미저장 구간은 다시 계산할 수 있습니다. 새 계약이나 다른 난수로 다시 시작할 때는 다른 실행 폴더를 정합니다. [상태와 저장 파일 설명](STAGES.md)

## 3. 계산 순서와 예산

| 단계 | `--smoke` 연결 시험 | `--full` 정규 계산 |
|---|---:|---:|
| 발행일 위험중립 MC 가격 | 2,048경로 | 262,144경로 |
| 최소분산 앵커와 잔차망 | 1개 + 5개 | 1개 + 5개 |
| 망 하나당 갱신당 경로 수 | 32 | 8,192 |
| 망 하나당 최대 갱신 수 | 2 | 10,000 |
| 독립 검증 경로 수 | 64 | 65,536 |
| 교정 임계값 추정 경로 수 | 각각 64 | 각각 65,536 |
| 최종 외부 평가 경로 수 | 16 | 1,000 |
| 교정 후보와 독립 검사 내부 경로 수 | 각각 64 | 각각 8,192 |

1. **가격 산출**. 계약별 지급액을 해당 지급일에서 발행일까지 할인한 평균을 초기 자본으로 씁니다. 이 금액은 같은 실행에서 학습·검증·평가에 공통으로 들어갑니다.
2. **부모 학습**. 무비용 MSE 앵커를 새로 학습하고 독립 검증에서 고른 가중치를 동결합니다. 서로 다른 초기화와 훈련 난수를 쓰는 잔차망 5개가 동일한 앵커를 공유합니다. 잔차망은 비용을 포함한 손실을 학습합니다. 검증 점수는 `MSE / 7.9 + λ × CVaR99 / 3.49`에 7.9를 곱한 값입니다. 각 망의 무거래구간 상·하한을 평균하고 직전 보유량을 그 구간에 투영합니다.
3. **교정 준비**. 동결한 앙상블의 손실을 별개 표본 두 벌로 계산해 제안용 `u`와 검사용 `gate_u`를 구합니다. 개별 잔차망의 임계값을 평균하지 않습니다.
4. **최종 모의평가**. 매 거래 시점의 조건부 미래 모의경로 A에서 후보를 만들고 별도 경로 B로 검사합니다. 이후 실제로 평가할 외부 모의경로와 A·B의 난수열은 구분됩니다. 정규 평가의 1,000경로에서 HE-CVaR99는 손실이 큰 10경로의 평균입니다. 이 실험은 역사 시세를 재생하지 않습니다.

## 4. 어떤 파일을 보관해야 하나요?

| 새 결과 폴더 안의 파일 | 용도 |
|---|---|
| `contract.yaml`, `plan.json`, `run.json` | 입력 사본, 입력 해시, 마스터·단계별 시드, 경로 수, 환경, 실행 상태 |
| `model/issuance_price.json` | 발행 프리미엄과 MC 표준오차 |
| `model/training.json`, `model/anchor/`, `model/r숫자/` | 학습 조건, 앵커와 5개 잔차망의 가중치·검증 이력 |
| `model/thresholds.json`, `model/u.npy`, `model/gate_u.npy` | 두 임계값과 계산 원장 |
| `stage1/summary.csv`, `stage1/index.html` | 부모 평가 직후 확인하는 무헤지·앙상블 결과 |
| `scenario/test_paths.npy` | 시장 모형 적용 전의 공통 표준정규 충격. 실제 시세와 구분하세요. |
| `stage1/blocks/`, `stage2/blocks/` | 무헤지·부모의 경로 원장과 교정 경로 원장 |
| `report/summary.csv`, `report/metrics.json`, `report/paths.csv` | 최종 성과표, 전략별 지표, 경로별 손익 |
| `report/ledger.npz`, `report/aggregate.json` | 그림을 다시 만들 때 읽는 집계 원장과 검증 정보 |
| `report/index.html`, `report/figures/` | 세 전략의 비교 화면과 개별 SVG 그림 |

중간에 다시 시작할 수 있도록 **실행 폴더 전체**를 보관합니다. 별도의 폴더에서 처음부터 같은 난수로 반복하려면 `run.json`에서 `master_seed` 숫자를 확인하세요. 아래 예시는 1절의 CPU 실습을 다시 계산하는 방법입니다. `12345`를 실제 시드로 바꾸고 같은 코드·환경·계산 예산을 사용하세요.

~~~console
python3 -B -m scripts.pipeline all runs/fresh_demo/contract.yaml --smoke --seed 12345 --run runs/fresh_replay
~~~

시드를 생략하면 새 63비트 정수를 뽑습니다. 지정할 때는 0 이상 2⁶³ 미만의 정수를 사용합니다. 같은 시드라도 GPU 기종이나 라이브러리의 연산 순서가 다르면 작은 수치 차이가 생길 수 있습니다. JSON에서 긴 정수를 복사할 때는 소수점으로 반올림하는 표 계산 프로그램을 피하세요.

## 5. 아주 작은 작업 폴더만 쓰고 싶을 때

완전한 사본에서 지워야 할 경로는 0개입니다. 신규 상품 전용 폴더를 물리적으로 분리하려면 Windows PowerShell에서 새 폴더를 만드세요. 아래 명령은 배포본 최상위에서 실행합니다. 기존 폴더가 있으면 먼저 새 이름을 정하세요.

~~~powershell
$dest = Join-Path (Get-Location) "..\ELS_Fresh"
if (Test-Path -LiteralPath $dest) { throw "이미 사용 중인 폴더입니다." }
New-Item -ItemType Directory -Path $dest | Out-Null
Copy-Item -LiteralPath els,scripts,examples -Destination $dest -Recurse
Copy-Item -LiteralPath requirements.txt,requirements-tested.txt -Destination $dest
Set-Location -LiteralPath $dest
python -B -m scripts.pipeline all examples/four_star.yaml --smoke --run runs/fresh_four
~~~

이 폴더에서 배포본 전체 지문 검사나 대표상품 재현은 할 수 없습니다. 예제 YAML 대신 직접 작성한 계약을 사용하세요. 새 출력을 만들 때 앵커 가중치만 지우거나 임계값 파일만 지우지 마세요. 같은 실험에 속한 가중치·검증 표본·체크포인트는 한 폴더에 같이 보관합니다.

원본의 `checkpoints/`, `reference/`, `results/`, `validation/`은 대표상품 재현용으로 그대로 보관하세요. 신규 학습 명령은 그 안의 자료를 읽지 않습니다. 이미 Python 환경이 준비되어 있다면 별도 폴더에 아래 파일만 복사해도 됩니다.

~~~text
새 폴더/
  els/                       패키지 전체
  scripts/                   실행 파일 전체
  examples/
    two_star.yaml            또는 본인이 준비한 입력
~~~

`els/reference.py`는 공통 성과 집계 함수도 담고 있으므로 `els/` 안의 Python 파일은 모두 유지합니다. 별도 폴더로 실행하면 그곳에서 새 `runs/`가 생성됩니다. 새 입력과 결과에는 회사 내부 정보가 포함될 수 있으므로 배포 저장소에 올리지 말고 별도로 보관하세요.

## 6. 기존 일괄 실행 명령을 유지하는 경우

기존 `scripts.new_product`는 가격 산출부터 교정 및 시각화까지 한 번에 실행해 `evaluation/index.html`, `evaluation/summary.csv`, `evaluation/metrics.json`을 저장합니다. `evaluation/simulation.json`과 `evaluation/blocks/`에는 시험 설정과 손익 원장이 있습니다. `run.json`의 `status`가 `complete`이면 정상 종료입니다.

아래 예제는 각각 독립된 일괄 실행입니다. `--output`에는 아직 존재하지 않는 새 폴더가 필요합니다. 이 명령은 기존 폴더를 자동으로 재개하지 않으므로 새 실험에는 2절의 `scripts.pipeline all` 또는 단계별 절차를 권합니다.

~~~console
python -B -m scripts.new_product examples/two_star.yaml --smoke --output runs/legacy_demo
python -B -m scripts.new_product examples/four_star.yaml --smoke --output runs/legacy_four
python -B -m scripts.new_product runs/my_product.yaml --full --device cuda:0 --output runs/legacy_product_01
python -B -m scripts.new_product runs/legacy_demo/contract.yaml --smoke --seed 12345 --output runs/legacy_replay
~~~

일괄 실행을 동일한 난수로 반복할 때는 마지막 명령의 `12345`를 원래 실행의 `master_seed`로 교체하세요.

**일괄 실행 도중 중단됐다면** `run.json`과 `contract.yaml`이 있는 기존 폴더를 지정하세요. 예를 들어 `runs/legacy_product_01`에서 중단된 작업은 다음과 같이 복구합니다. `resume`은 원래의 일괄 실행을 이어서 `evaluation/`에 마칩니다.

~~~console
python3 -B -m scripts.pipeline status --run runs/legacy_product_01
python3 -B -m scripts.pipeline resume --run runs/legacy_product_01
~~~

이미 완료한 일괄 실행에서 새 형식의 표와 그림만 만들려면 아래 명령을 사용합니다. `report/index.html`을 확인하세요. `els train`로 만든 개별 모델 폴더에는 이 명령을 사용하지 않습니다.

~~~console
python3 -B -m scripts.pipeline report --run runs/legacy_product_01
~~~
