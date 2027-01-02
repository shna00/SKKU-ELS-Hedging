# SKKU ELS Hedging

**기술이전 실습 및 성과 자료** · 3년물 ELS 8종 · 계약별 5시드 Residual DH와 Weighted BGDH

발행 조건과 시장 입력을 받아 자산별 목표 보유량을 정하고, 거래비용·상환·청산을 반영한 손익을 계산합니다. 교육용 계약과 기존 결과를 함께 제공합니다. 주문을 증권사로 전송하지 않습니다.

**[최신 코드와 실습 ZIP](https://github.com/shna00/SKKU-ELS-Hedging/archive/refs/heads/main.zip)** · [설치 순서](../docs/INSTALL.md) · [가격팀 연동 점검](../docs/PRICING_HANDOFF.md)

## 새 상품을 실행할 때는 여기서 시작하세요

**처음부터 최종 보고서까지 한 번에 실행하려면 `all`**, 부모 성과를 먼저 검토하려면 **`stage1`**으로 시작하세요. 두 방식은 같은 학습·교정 코드와 파일 형식을 사용합니다. 아래 두 정규 실행 예시 중 **한 가지**만 선택하세요.

[실행과 복구 안내](../docs/STAGES.md) · [계약·시장·비용 입력](../docs/INPUTS.md) · [기존 8종을 학습 없이 재현](../docs/REPRODUCTION.md) · [일괄·단계별 결과 비교](../validation/all.md)

### 1. 설치 확인용 예제를 실행합니다

[설치](../docs/INSTALL.md) 후 `MANIFEST.json`이 있는 폴더에서 다음 한 줄을 실행하세요. Windows 가상환경에서는 `python3` 대신 `python`을 사용합니다.

~~~bash
python3 -B -m scripts.pipeline all examples/four_star.yaml --smoke --seed 20261230 --run runs/demo01
~~~

`runs/demo01/report/index.html`에서 무헤지, 5시드 앙상블, Weighted BGDH가 모두 보이면 됩니다. **`--smoke`는 외부 16경로로 실행 흐름을 확인하는 용도입니다.** 상품 성능을 판단할 때는 `--full`을 쓰세요.

### 2. 내 상품을 등록하고 실행 방식을 선택합니다

[상품 파일 작성 방법](../docs/QUICKSTART.md#2-새-상품-입력-파일-만들기)에 따라 `runs/my_product.yaml`에 계약 조건, 시장 모수, 거래비용을 입력하세요. `--run`에는 프로그램이 새로 만들 폴더 이름을 지정하세요. 시드를 생략하면 새 난수를 뽑아 기록합니다.

**A. 한 번에 실행**　아래 한 줄로 학습 → 교정 → 집계 → 시각화까지 진행합니다. 교정 중에도 `runs/product_01/stage1/index.html`에서 부모 성과를 먼저 볼 수 있습니다.

~~~bash
python3 -B -m scripts.pipeline all runs/my_product.yaml --full --device cuda:0 --run runs/product_01
~~~

한 서버의 GPU 두 장으로 교정하려면 위 명령 끝에 `--devices cuda:0 cuda:1`을 붙이세요. 학습은 `--device` 한 장에서, 교정은 `--devices` 목록에 있는 장치에서 경로 묶음을 나누어 실행합니다.

**B. 한 단계씩 실행**　아래 각 줄은 독립적인 명령입니다. 첫 줄만 실행하면 부모 평가까지 마치고 멈춥니다. 이후 원하는 시점에 같은 폴더로 다음 줄을 실행하세요.

~~~bash
python3 -B -m scripts.pipeline stage1 runs/my_product.yaml --full --device cuda:0 --run runs/product_01
python3 -B -m scripts.pipeline stage2 --run runs/product_01
python3 -B -m scripts.pipeline report --run runs/product_01
~~~

| 명령 | 처리 내용 | `runs/product_01/` 아래 결과 |
|---|---|---|
| `stage1` | 발행가 산출, 앵커와 잔차망 5개 학습, 무헤지·부모 평가 | `stage1/index.html`, `stage1/summary.csv` |
| `stage2` | 저장된 가중치와 같은 외부 경로로 Weighted BGDH 교정 | `stage2/blocks/`, `stage2/orders/` |
| `report` | 세 전략의 표와 그림 생성 | **`report/index.html`**, `report/summary.csv`, `report/figures/` |

표와 경로별 손익만 만들려면 `report` 대신 `aggregate`를 실행하세요. 집계 후 그림만 다시 만들 때는 `plot`을 사용합니다. 이 세 명령은 GPU 없이 저장한 결과를 읽습니다.

### 3. 중단 후에는 같은 폴더로 이어갑니다

중단할 때는 Ctrl+C를 한 번 누르고 종료를 기다리세요. 다른 터미널이나 재시작 후에는 첫 줄로 상태를 확인하세요. 중단된 경우에만 둘째 줄을 실행합니다.

~~~bash
python3 -B -m scripts.pipeline status --run runs/product_01
python3 -B -m scripts.pipeline resume --run runs/product_01
~~~

- **`all`로 시작했다면** 마지막 저장 지점에서 남은 작업을 거쳐 최종 보고서까지 만듭니다.
- **단계별로 시작했다면** 중단한 명령만 마칩니다. 완료한 `stage1`에 `resume`을 호출해도 교정을 시작하지 않습니다.
- **`report` 집계 후 그림 생성이 멈췄다면** `resume`은 그림부터 만듭니다. 이미 끝난 실행에 `resume`을 써도 재학습하지 않습니다.
- **보관할 때는 실행 폴더 전체를 복사하세요.** 마지막 저장 이후 일부 계산은 다시 할 수 있습니다. 재개할 때 YAML과 시드를 다시 지정하거나 같은 폴더로 `all`을 새로 실행할 필요가 없습니다. [저장 주기와 오류 복구](../docs/STAGES.md)

## [새 상품 실행 가이드 · 7단계 바로가기](../docs/QUICKSTART.md)

**처음이라면 1~4단계부터 시작하세요.** 4스타 예제로 입력과 실행을 확인할 수 있습니다. 학습한 모델이 있다면 [7단계 일별 헤징](../docs/QUICKSTART.md#7-일별-헤징-수량-조회)으로 바로 이동하세요.

| 단계별 명령 보기 | 할 일 |
|---|---|
| [1. 프로그램 폴더로 이동](../docs/QUICKSTART.md#1-프로그램-폴더로-이동) | Python 환경과 CUDA를 확인합니다. |
| [2. 새 상품 입력 파일 만들기](../docs/QUICKSTART.md#2-새-상품-입력-파일-만들기) | 4스타 예제를 `runs/my_product.yaml`로 복사합니다. |
| [3. 상품 조건 수정](../docs/QUICKSTART.md#3-상품-조건-수정) | 계약·조기상환·시장 모수·거래비용을 입력합니다. |
| [4. 소규모 실행 확인](../docs/QUICKSTART.md#4-소규모-실행-확인) | CPU에서 16경로로 학습과 평가를 시험합니다. |
| [5. 정규 학습과 평가 실행](../docs/QUICKSTART.md#5-정규-학습과-평가-실행) | GPU에서 새 모델을 학습하고 1,000경로를 평가합니다. |
| [6. 결과 확인](../docs/QUICKSTART.md#6-결과-확인) | 성과표 `summary.csv`와 그림 `index.html`을 엽니다. |
| [7. 일별 헤징 수량 조회](../docs/QUICKSTART.md#7-일별-헤징-수량-조회) | `runs/today.json`에 관측일과 종가를 넣고 `order`를 확인합니다. |

[신규 상품 학습 안내서](../docs/NEW_PRODUCT.md) · [상품 및 시장 입력 안내서](../docs/INPUTS.md) · [일별 헤징 운용 안내서](../docs/OPERATIONS.md)

**기존 발표 결과를 확인하시나요?**　[8종 · 2,000경로 재현 명령](../docs/REPRODUCTION.md) · [누적 성과표와 그림](../results/reference/README.md#combined)

## 실습 노트와 그래프

**대표 8종의 발표 수치 확인**　[기존 1,000경로](../results/reference/README.md#original) · [추가 1,000경로](../results/reference/README.md#repeat) · [누적 2,000경로](../results/reference/README.md#combined)

[추가 일별 시세 8개](../reference/repeat/markets/) · [경로별 할인손익 16,000행](../results/samples/paths.csv) · [전략별 지표 216행](../results/samples/strategies.csv) · [재현 명령과 확인 순서](../docs/REPRODUCTION.md)

누적 Weighted BGDH의 상품별 평균 MSE는 **5.7711**, 상품별 CVaR99 평균은 **2.7521**입니다. 16,000행의 손실을 한데 모은 CVaR99는 **3.4954**로 3.49를 소폭 넘습니다. 실습 11에서 각 집계 과정을 볼 수 있습니다.

**오프라인 실습**　[최신 ZIP](https://github.com/shna00/SKKU-ELS-Hedging/archive/refs/heads/main.zip)을 모두 풀고 `START_HERE.html`을 브라우저에서 여세요. **실습 노트 12개 보기**를 누르면 흰 배경에 설명, 코드, 표와 그림이 함께 열립니다. 코드를 실행하려면 Jupyter 또는 VS Code에서 `notebooks` 폴더의 `.ipynb` 파일을 여세요.

**[8개 상품의 산점도와 PnL 분포 보기](../results/reference/README.md)** · [실습 목록](../notebooks/README.md) · [실습 11에서 그림 그리기](../notebooks/11_performance_evaluation.ipynb)

![한국투자증권 11690회 상환 시점 산점도와 할인 손익 분포](../results/reference/figures/11690.svg)

왼쪽은 무헤지를 포함한 세 전략의 같은 경로를 보여줍니다. 오른쪽은 두 헤지 전략의 손익을 40개 구간으로 나누어 비교합니다. ZIP의 `results/reference/index.html`에서는 전체 범위로 전환할 수 있습니다.

## 처음 방문하셨다면

| 하고 싶은 일 | 시작할 곳 |
|---|---|
| 결과만 확인 | [누적 성과 CSV](../results/reference/combined/summary.csv) · [검증 범위와 수치 차이](../validation/REPORT.md) |
| PnL 분포와 산점도 열기 | [상품별 그림](../results/reference/README.md) · ZIP을 푼 뒤 `START_HERE.html`에서 **누적 2,000경로 성과와 그림**을 선택하세요. |
| 실행 환경과 설치 | [Windows 및 Linux 설치](../docs/INSTALL.md) · [전체 명령 모음](../README.md) |
| 실습 수업 진행 | [기술이전 실습안](../docs/WORKSHOP.md) · [첫 번째 노트북](../notebooks/00_environment_setup.ipynb) |
| 계약·모수 변경 | [입력 규격](../docs/INPUTS.md) · [대표상품 11690회](../config/11690.yaml) · [2자산 단기 예시](../examples/two_star.yaml) |
| 수식·주문 확인 | [네트워크와 회계](../docs/ARCHITECTURE.md) · [일별 운용](../docs/OPERATIONS.md) · [수치 민감도](../docs/NUMERICS.md) |

### 1. 배포 파일 검사

압축을 푼 폴더 또는 복제한 저장소에서 `MANIFEST.json`이 보이는 위치로 이동하세요. Python 3.11 표준 라이브러리만으로 보관된 파일과 기록을 검사할 수 있습니다.

~~~powershell
py -3.11 -B scripts/check_delivery.py
~~~

### 2. CPU로 첫 실행

[설치 안내](../docs/INSTALL.md)에 따라 Python 3.11 환경을 활성화합니다. Windows 검증 환경은 3.11.18과 PyTorch 2.9.1+cu128입니다. 아래 실습은 새 출력 폴더를 사용합니다.

~~~powershell
python -B scripts/check_env.py
python -B -m unittest discover -s tests -q
python -B -m els demo examples/two_star.yaml --model runs/demo-model --output runs/demo-test
~~~

`runs/demo-test/index.html`에서 단기 실습의 손익을 확인합니다. 예제는 2회 갱신과 16개 평가 경로로 동작을 확인합니다.

이어서 [일별 주문과 체결 기록](../docs/OPERATIONS.md)을 실행할 수 있습니다. 공식 환경 검사는 PyTorch 2.9.1+cu128 설치를 확인합니다. 이 빌드로 GPU가 없는 PC에서도 CPU 실습을 할 수 있습니다.

### 3. 이미 학습한 대표상품의 발행일 주문 조회

프로젝트 폴더에서 다음 Python 코드를 실행하세요. 주문서는 저장되지 않으며 증권사 전송도 없습니다.

~~~python
from els.hedging import Hedger

desk = Hedger.representative("11690", strategy="ens")
order = desk.recommend(desk.next_date, list(desk.m.issue_closes))
print(order["action"], order["target"])
~~~

첫 주문의 목표 수량은 약 −0.028748, 0.041192, 0.004972입니다. `strategy="weighted"`는 내부 경로를 사용해 후보를 검사하므로 계산 시간이 더 필요합니다. 예제에서는 [07 체크포인트 확인](../notebooks/07_residual_training.ipynb)과 [09 교정 승인·기각 비교](../notebooks/09_weighted_bgdh.ipynb)도 제공합니다.

### 4. 대표상품 재현

~~~powershell
python -B -m scripts.reproduce parents --sample both --device cpu --threads 2
python -B -m scripts.reproduce verified --sample both --device cpu --threads 2
~~~

첫 명령은 저장한 가중치로 부모와 비교 정책을 평가합니다. 두 번째 명령은 보관 주문과 보완 주문으로 전 기간의 현금계정과 손익을 다시 계산합니다. 매일 후보를 처음부터 생성하는 전체 재실험은 [실행 안내](../README.md)의 `full` 절차를 따릅니다.

## 결과를 읽는 기준

- 실제 발행 조건과 발행일 시장을 사용한 위험중립 모의실험입니다. 계약별로 1,000경로씩 두 회차를 같은 동결 모형으로 평가했습니다.
- 액면 100, 당일 종가 체결, 편도 3bp, 잔여 보유량 청산을 가정합니다. MSE는 할인 손익의 제곱평균, 상품별 HE-CVaR99는 각 회차의 최악 10경로, 누적의 최악 20경로를 사용합니다.
- 최소분산 앵커와 무거래구간을 계약별로 학습합니다. 시드 5개의 구간 양끝을 각각 평균하고 보유량을 한 번 투영합니다. 교정 시 후보 생성과 독립 검사를 분리합니다.
- 계약이 달라지면 입력·상환 일정과 초기 자본을 검토하고 해당 계약에 맞는 모델을 준비합니다. 검증된 계약 범위와 외부 가격 연동의 한계는 [상세 설명](../README.md)을 확인하세요.

저장소에는 대표상품의 발행 시장 입력, 학습 가중치, 모의 원장이 포함됩니다. 공유 범위는 기관 사이의 기술이전 약정에 따릅니다.
