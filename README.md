# ELS 헤징 의사결정 시스템

**기술이전 실습 및 성과 자료**  [가격팀과 계약·가격 확인하기](docs/PRICING_HANDOFF.md) · [배포본 검증](validation/REPORT.md) · [학습된 8종으로 바로 주문 조회하기](docs/OPERATIONS.md#대표상품-첫-주문-조회)

계약을 한 번 등록하고 발행일 시장과 비용 조건을 정합니다. 미래 경로를 모의 생성해 **계약별 앵커와 5시드 Residual DH**를 학습하고, **Weighted BGDH**로 오늘의 목표 보유량을 검사합니다. 운용 중에는 다음 날짜의 종가와 체결 내역을 받아 포지션과 현금을 갱신합니다. 상환이 확정된 날 전량 청산하고 지급일까지의 현금흐름을 구분합니다.

[최신 ZIP](https://github.com/shna00/SKKU-ELS-Hedging/archive/refs/heads/main.zip) · [설치 순서](docs/INSTALL.md)

## 새 상품을 실행할 때는 여기서 시작하세요

**처음부터 최종 보고서까지 한 번에 실행하려면 `all`**, 부모 성과를 먼저 검토하려면 **`stage1`**으로 시작하세요. 두 방식은 같은 학습·교정 코드와 파일 형식을 사용합니다. 아래 두 정규 실행 예시 중 **한 가지**만 선택하세요.

[실행과 복구 안내](docs/STAGES.md) · [계약·시장·비용 입력](docs/INPUTS.md) · [기존 8종을 학습 없이 재현](docs/REPRODUCTION.md) · [일괄·단계별 결과 비교](validation/all.md)

### 1. 설치 확인용 예제를 실행합니다

[설치](docs/INSTALL.md) 후 `MANIFEST.json`이 있는 폴더에서 다음 한 줄을 실행하세요. Windows 가상환경에서는 `python3` 대신 `python`을 사용합니다.

~~~bash
python3 -B -m scripts.pipeline all examples/four_star.yaml --smoke --seed 20261230 --run runs/demo01
~~~

`runs/demo01/report/index.html`에서 무헤지, 5시드 앙상블, Weighted BGDH가 모두 보이면 됩니다. **`--smoke`는 외부 16경로로 실행 흐름을 확인하는 용도입니다.** 상품 성능을 판단할 때는 `--full`을 쓰세요.

### 2. 내 상품을 등록하고 실행 방식을 선택합니다

[상품 파일 작성 방법](docs/QUICKSTART.md#2-새-상품-입력-파일-만들기)에 따라 `runs/my_product.yaml`에 계약 조건, 시장 모수, 거래비용을 입력하세요. `--run`에는 프로그램이 새로 만들 폴더 이름을 지정하세요. 시드를 생략하면 새 난수를 뽑아 기록합니다.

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
- **보관할 때는 실행 폴더 전체를 복사하세요.** 마지막 저장 이후 일부 계산은 다시 할 수 있습니다. 재개할 때 YAML과 시드를 다시 지정하거나 같은 폴더로 `all`을 새로 실행할 필요가 없습니다. [저장 주기와 오류 복구](docs/STAGES.md)

## [새 상품 실행 가이드 · 7단계 바로가기](docs/QUICKSTART.md)

**처음이라면 1~4단계부터 시작하세요.** 4스타 예제로 입력과 실행을 확인할 수 있습니다. 학습한 모델이 있다면 [7단계 일별 헤징](docs/QUICKSTART.md#7-일별-헤징-수량-조회)으로 바로 이동하세요.

| 단계별 명령 보기 | 할 일 |
|---|---|
| [1. 프로그램 폴더로 이동](docs/QUICKSTART.md#1-프로그램-폴더로-이동) | Python 환경과 CUDA를 확인합니다. |
| [2. 새 상품 입력 파일 만들기](docs/QUICKSTART.md#2-새-상품-입력-파일-만들기) | 4스타 예제를 `runs/my_product.yaml`로 복사합니다. |
| [3. 상품 조건 수정](docs/QUICKSTART.md#3-상품-조건-수정) | 계약·조기상환·시장 모수·거래비용을 입력합니다. |
| [4. 소규모 실행 확인](docs/QUICKSTART.md#4-소규모-실행-확인) | CPU에서 16경로로 학습과 평가를 시험합니다. |
| [5. 정규 학습과 평가 실행](docs/QUICKSTART.md#5-정규-학습과-평가-실행) | GPU에서 새 모델을 학습하고 1,000경로를 평가합니다. |
| [6. 결과 확인](docs/QUICKSTART.md#6-결과-확인) | 성과표 `summary.csv`와 그림 `index.html`을 엽니다. |
| [7. 일별 헤징 수량 조회](docs/QUICKSTART.md#7-일별-헤징-수량-조회) | `runs/today.json`에 관측일과 종가를 넣고 `order`를 확인합니다. |

[신규 상품 학습 안내서](docs/NEW_PRODUCT.md) · [상품 및 시장 입력 안내서](docs/INPUTS.md) · [일별 헤징 운용 안내서](docs/OPERATIONS.md)

**기존 발표 결과를 확인하시나요?**　[8종 · 2,000경로 재현 명령](docs/REPRODUCTION.md) · [누적 성과표와 그림](results/reference/README.md#combined)

## 실습 노트와 그래프

**대표 8종의 발표 수치 확인**　[기존 1,000경로](results/reference/README.md#original) · [추가 1,000경로](results/reference/README.md#repeat) · [누적 2,000경로](results/reference/README.md#combined)

[추가 일별 시세 8개](reference/repeat/markets/) · [경로별 할인손익 16,000행](results/samples/paths.csv) · [전략별 지표 216행](results/samples/strategies.csv) · [재현 명령과 확인 순서](docs/REPRODUCTION.md)

누적 Weighted BGDH의 상품별 평균 MSE는 **5.7711**, 상품별 CVaR99 평균은 **2.7521**입니다. 16,000행의 손실을 한데 모은 CVaR99는 **3.4954**로 3.49를 소폭 넘습니다. 실습 11에서 각 집계 과정을 볼 수 있습니다.

**오프라인 실습**　[최신 ZIP](https://github.com/shna00/SKKU-ELS-Hedging/archive/refs/heads/main.zip)을 모두 풀고 `START_HERE.html`을 브라우저에서 여세요. **실습 노트 12개 보기**를 누르면 흰 배경에 설명, 코드, 표와 그림이 함께 열립니다. 코드를 실행하려면 Jupyter 또는 VS Code에서 `notebooks` 폴더의 `.ipynb` 파일을 여세요.

[실습 목록](notebooks/README.md) · [8개 상품의 산점도와 PnL 분포](results/reference/README.md)

**이 패키지에서 바로 할 수 있는 일**

|목적|먼저 열 파일|
|---|---|
|8개 대표상품의 성과와 PnL 그림 보기|[상품별 그림](results/reference/README.md) · 압축 해제 후 `results/reference/index.html` 열기 · [수치표 CSV](results/reference/summary.csv)|
|재현 수준과 남은 차이 확인|[검증 보고서](validation/REPORT.md) · [원본 코드 대조](validation/comparison.md) · [민감도 사례](docs/NUMERICS.md)|
|가격팀과 같은 환경으로 준비|[설치 안내](docs/INSTALL.md) · [환경 점검 결과](validation/environment_cuda.json)|
|교안으로 기술이전 진행|[수업 순서와 발표 시연](docs/WORKSHOP.md) · [첫 노트북](notebooks/00_environment_setup.ipynb)|
|회사 계약으로 입력 교체|[시장·약관 명세](docs/INPUTS.md) · [3년물 예시](config/11690.yaml) · [4자산 전망 예시](examples/four_star.yaml)|
|수식과 코드 연결|[모델 및 원장 해설](docs/ARCHITECTURE.md) · [일별 운용과 가격 연동](docs/OPERATIONS.md)|

## 1. 처음 실행하는 분께

작업 폴더 최상위에서 한양대 환경과 일치하는 Python 3.11 환경을 선택합니다. Windows 예시입니다. 환경을 이미 준비했다면 새로 설치할 필요가 없습니다.

~~~powershell
.\install.ps1 -TestedWindowsLock
.\.venv\Scripts\Activate.ps1
python -B scripts/check_env.py --require-lock
python -B -m unittest discover -s tests -v
~~~

신규 계약으로 짧은 실습을 하려면 아래 한 줄이면 됩니다. 처음에는 CPU에서 실행하는 것이 편합니다. 이 예제는 두 번의 업데이트와 16개 평가 경로로 전체 동작만 확인합니다. 정식 결과와 비교하지 않습니다.

~~~powershell
python -m els demo examples/two_star.yaml --model runs/demo-model --output runs/demo-test
~~~

`runs/demo-test/index.html`을 엽니다. [배포 시점의 실습 결과](results/demo/index.html)도 포함했습니다. 폴더 이름이 다른 모델이나 실험과 겹치면 새 이름을 사용합니다. 같은 설정과 체크포인트는 중단 후 다시 이어갈 수 있습니다.

## 2. 대표상품 검산과 신규 학습은 다릅니다

8개 대표 계약의 가격·모델·평가 원장은 각각 `reference`와 `checkpoints`에 포함했습니다. 아래 두 명령에는 원시 SBA 자료와 연구 저장소가 필요 없습니다. 새 기록은 `results/verification`으로 분리합니다.

~~~powershell
python -m scripts.reproduce parents --sample both --device cpu
python -m scripts.reproduce verified --sample both --device cpu
~~~

첫 명령은 저장한 가중치로 8개 상품 각각 무헤지, 앵커, 5시드 개별 모형과 앙상블을 처음부터 다시 평가합니다. 둘째 명령은 보관 주문과 검증 중 복원한 말단 주문을 시세에 순서대로 적용해 청산까지 재결산합니다. 교정 후보를 매일 다시 뽑는 전량 재실행은 `python -m scripts.reproduce full --device cuda:0 --issue 11690`으로 별도 요청합니다. 그 작업은 매우 깁니다. 원래 명령은 기존 표본이 기본값입니다. 두 회차는 --sample both, 추가 표본은 --sample repeat를 지정하세요. 누적 성과는 두 회차 원장을 연결해 다시 계산합니다.

## 3. 기존 개별 명령을 사용하는 경우

처음 시작한다면 [단계별 실행](docs/STAGES.md)을 사용하세요. 아래는 예전 모델을 다루거나 계산 조건을 직접 지정하려는 개발자용입니다. 기본 난수 설정과 파일 구조가 다르므로 아래의 모델 폴더를 `scripts.pipeline --run`에 넣지 마세요.

새 난수를 쓰는 일괄 실행은 [새 계약 안내](docs/NEW_PRODUCT.md)를 따르세요. 아래는 단계별 기본 시드를 유지하는 개별 명령입니다. 예시의 11690회는 3자산 KI 스텝다운입니다. YAML 사본에서 날짜, 기준가격, 지급일과 지급액, 비용률, 시점별 전망을 변경합니다. 날짜가 바뀌면 달력도 반드시 교체해야 합니다. 정식 실행 예시는 CUDA 장치를 보유한 경우입니다. 단일 평가 묶음의 메모리가 부족하면 `--q`와 `--chunk`부터 줄입니다. 수치 재현을 비교할 때는 묶음 크기도 함께 기록합니다.

~~~powershell
python -m els price config/11690.yaml --device cuda:0
python -m els train config/11690.yaml --device cuda:0 --model runs/new-model
python -m els evaluate config/11690.yaml --device cuda:0 --model runs/new-model --output runs/new-test --paths 1000 --inner 8192 --outer 16 --q 2 --chunk 2048
~~~

`price`는 선택적인 사전 확인입니다. `train`은 별도의 가격 표본으로 초기 자본을 한 번 확정해 같은 금액을 모든 정책에 적용합니다. 기존 가격과 난수까지 맞추는 검산은 `scripts/prices.py`가 담당합니다. 모델별 초기 프리미엄을 바꿔 성과를 비교하지 않습니다.

`evaluate`는 무헤지·부모·교정을 같은 경로에서 비교합니다. 부모 결과만 먼저 보려면 `--parents-only`를 추가하고 별도 결과 폴더를 사용합니다. 완료된 평가 묶음은 재실행 시 해시와 설정을 확인합니다. 시험 경로를 새로 뽑으려면 다른 `--stream` 이름과 출력 폴더를 같이 지정합니다.

## 4. 지원 범위

- 자산 수와 평가 회차를 입력받아 계약에 맞는 네트워크를 구성합니다. 1·2·4자산은 짧은 종단 실습을 했고, 3자산은 대표상품 8개로 기존 결과와 대조했습니다. 입력 형태가 같은 다른 계약에도 기존 가중치를 자동 전용하지 않습니다.
- 최저성과 기준 스텝다운, 종가 기준 KI, 발행 이후 누적 장벽을 갖는 리자드 및 노KI형을 지원합니다. 유럽형 만기만 존재하는 경우도 지급식이 맞아야 합니다. 자산마다 다른 통화의 환전·콴토, 장중 연속 관측, 월지급과 기억 쿠폰, 선물 승수 및 정수 주문은 포함하지 않았습니다.
- 발행일 시장에서 상관 GBM을 사용합니다. 기본은 위험중립입니다. 향후 변동성·상관·배당·가격 드리프트에 작성일을 붙일 수 있습니다. 발행일 이후 관측값으로 과거 시뮬레이션을 수정하지 않습니다.
- 입력자료에 해당일 유효 종가가 있고 같은 종가에 체결하는 연구 가정을 유지합니다. 실거래에서는 체결가와 비용을 직접 기록할 수 있습니다. 거래소나 증권사에 주문을 전송하지 않습니다.
- 한양대 가격팀과 직접 의존성 13개를 통일했습니다. 이 패키지의 JSON은 양쪽 약관을 대조한 외부 가격을 입력하는 형식입니다. 외부 신경망의 학습 가중치, 거래소 시세 원본, 브로커 접속정보를 포함하지 않았습니다. 외부 모형 가격 사용 전에 약관과 지급일이 같은지 확인해야 합니다.

## 5. 코드와 자료 구성

|경로|내용|
|---|---|
|`scripts/pipeline.py`, `els/stages.py`|단계별 명령, 학습 및 교정의 실행 순서와 상태 조회|
|`els/journal.py`, `scripts/reference_blocks.py`|교정 주문 기록과 복원, 대표상품 전량 재탐색 재개|
|`els/staged_results.py`|경로·전략 대조, 손익 종합과 시각화|
|`els/config.py`, `calibration.py`, `engine.py`|설정 검증, 실제 원자료로 모수 산출, 시장·약관·현금계정|
|`els/pricing.py`, `experiment.py`|발행가격, 계약별 학습과 공통 경로 평가|
|`els/models.py`, `training.py`, `fast.py`|입력 특성, 최소분산 앵커, 잔차망, 임계값 및 평가 가속|
|`els/stable48.py`, `correction.py`, `joint_stage2.py`, `dual_policy.py`, `newbank.py`|구간 평균, 조건부 경로, 공동점수 미분과 독립 검사|
|`els/hedging.py`, `report.py`|일별 운용, 체결 확인·재개, 성과표·히스토그램·산점도|
|`config`, `examples`|실제 대표상품 조건 8종과 교육용 단기 예제 3종|
|`tests`, `scripts`, `validation`|테스트, 재현 도구, 배포 시점의 검증 근거|
|`reference`, `checkpoints`|발행시장·외부 난수·기존 주문·성과 원장과 동결 가중치|

배포 전 검사를 다시 하려면 `python -B scripts/compare_sources.py --verify`로 배포 소스와 비교 기록을 대조하세요. 원래 연구 폴더에 의존하는 상세 절차는 [검증 안내](validation/REPORT.md)에 구분해 두었습니다.

