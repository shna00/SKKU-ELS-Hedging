# 학습, 교정, 보고서를 한 번에 또는 단계별로 실행하는 방법

**처음부터 보고서까지 자동으로 진행하려면 `all`을 실행하세요.** 부모 성과를 보고 교정 여부를 결정하려면 `stage1`으로 시작합니다. 두 방식은 같은 계산과 저장 경로를 사용하며, 중간에 멈춘 뒤 `resume`으로 이어갈 범위가 다릅니다.

[설치](INSTALL.md) · [상품 파일 작성과 일별 주문](QUICKSTART.md) · [대표 8종의 발표 수치 재현](REPRODUCTION.md) · [일괄 실행 검증](../validation/all.md) · [단계 분리 검증](../validation/stages.md)

## 1. 어떤 명령이 필요한가요?

| 지금 필요한 것 | 실행할 명령 | 읽어 볼 결과 |
|---|---|---|
| 새 상품의 학습부터 보고서까지 | `all` | `stage1/index.html`에 부모 성과를 먼저 저장한 뒤 `report/index.html`까지 자동 생성 |
| 새 계약의 가격과 부모 성과 | `stage1` | `stage1/index.html`에서 무헤지와 부모 비교 |
| 학습한 부모를 이용한 교정 | `stage2` | `stage2/blocks/`에 경로 묶음별 교정 손익 저장 |
| 세 전략의 표와 그림 | `report` | `report/index.html`, `report/summary.csv` |
| 성과표와 경로별 숫자만 | `aggregate` | `report/summary.csv`, `report/paths.csv` |
| 집계해 둔 결과에서 그림만 | `plot` | `report/index.html`, `report/figures/` |
| 실행 상태 또는 중단된 계산 | `status` → 필요할 때 `resume` | 저장된 학습 단계, 전략별 경로 수, 진행 중인 묶음의 주문 저장 횟수 |

아래 명령은 압축을 푼 저장소의 `MANIFEST.json`이 보이는 위치에서 실행합니다. Linux에서는 `python3`, Windows에서 가상환경을 활성화했다면 `python`을 쓰세요. `all`과 `stage1`은 **아직 존재하지 않는 폴더**에 새 실험을 만듭니다. 이후 명령은 같은 `--run` 경로를 사용합니다.

## 2. 처음에는 4스타 예제로 연결만 확인합니다

CPU에서 다음 한 줄을 실행합니다. 아래 예제에서 고정한 시드는 설치 확인용입니다.

~~~bash
python3 -B -m scripts.pipeline all examples/four_star.yaml --smoke --seed 20261230 --run runs/demo01
~~~

마지막에 `runs/demo01/report/index.html`을 열어 **무헤지, 5시드 앙상블, Weighted BGDH** 세 전략이 모두 있는지 보세요. 이 예제는 업데이트 최대 2회, 외부 16경로, 교정 내부 64경로로 흐름을 확인합니다. 정규 성과를 판단할 때에는 다음 절을 사용합니다.

## 3. 실제로 등록할 새 상품을 준비합니다

[입력 항목 해설](INPUTS.md)을 따라 계약, 달력, 시장 모수, 비용을 한 YAML에 입력합니다. 이미 만든 파일이 있다면 아래 복사 명령을 건너뛰세요.

~~~bash
mkdir -p runs
cp -n examples/four_star.yaml runs/my_product.yaml
nano runs/my_product.yaml
~~~

**자동 실행과 단계별 실행 중 하나를 고르세요.** 같은 상품을 두 번 학습할 필요가 없습니다.

### 자동 실행 · 학습부터 보고서까지

~~~bash
python3 -B -m scripts.pipeline all runs/my_product.yaml --full --device cuda:0 --run runs/product_01
~~~

이 명령은 Stage 1 → Stage 2 → 집계 → 시각화 순서로 실행합니다. 교정을 기다리는 동안 `runs/product_01/stage1/index.html`을 열어 부모 성과를 볼 수 있습니다. 완료 후에는 `runs/product_01/report/index.html`을 여세요. 이미 실행 중이거나 완료한 폴더에 `all`을 다시 실행하지 마세요.

여러 GPU를 쓰려면 위 명령 대신 아래처럼 실행하세요. 예시에서는 `cuda:0` 한 장에서 부모를 학습하고, 교정할 때만 두 장을 사용합니다.

~~~bash
python3 -B -m scripts.pipeline all runs/my_product.yaml --full --run runs/product_01 --device cuda:0 --devices cuda:0 cuda:1
~~~

| `all`의 장치 옵션 | Stage 1 학습·부모 평가 | Stage 2 교정 |
|---|---|---|
| 생략 | CPU | CPU |
| `--device cuda:0` | GPU 0 | GPU 0 |
| `--devices cuda:0 cuda:1` | 목록의 첫 장인 GPU 0 | GPU 0·1 |
| `--device cuda:1 --devices cuda:0 cuda:1` | GPU 1 | GPU 0·1 |

### 단계별 실행 · 각 명령이 끝난 뒤 직접 다음 단계 시작

아래는 `all`을 사용하지 않고 새 실험을 시작할 때의 순서입니다.

### Stage 1 · 발행가 산출, 부모 학습과 부모 평가

~~~bash
python3 -B -m scripts.pipeline stage1 runs/my_product.yaml --full --device cuda:0 --run runs/product_01
~~~

1. `contract.yaml`에 입력 사본을 보관합니다. `plan.json`에는 시드와 계산 조건, `run.json`에는 실행 상태와 진행 기록을 저장합니다. 시드를 생략하면 새 마스터 시드를 한 번 뽑습니다.
2. 배포판의 기존 방법으로 발행 프리미엄을 산출합니다. 정규 MC 가격 표본은 262,144개입니다. 이후 전략들은 같은 초기 자본을 사용합니다.
3. 최소분산 앵커를 학습한 다음, 앵커를 고정하고 서로 다른 초기값의 잔차망 5개를 학습합니다. 기본 학습 묶음은 8,192경로입니다. 검증 성과에 따라 최적 가중치를 저장하고 조기 종료할 수 있습니다.
4. 임계값을 확정해 `model/thresholds.json`에 저장합니다. 최종 평가용 외부 난수는 `scenario/test_paths.npy`에 따로 저장합니다. 이 파일은 시장 변환 전의 충격입니다.
5. 무헤지와 앙상블 부모를 같은 외부 1,000경로에서 평가하고 **여기서 종료**합니다. 교정 후보의 미래 경로 탐색은 실행하지 않습니다.

`runs/product_01/stage1/summary.csv`에 두 전략이 있는지, 상태가 `stage1_done`인지 확인하세요. `model/`만 복사해 두면 같은 외부 표본의 재개 기록이 빠집니다. 이관 시에는 작업 종료 후 `runs/product_01` 전체를 복사합니다.

### Stage 2 · Weighted BGDH 교정만 실행

~~~bash
python3 -B -m scripts.pipeline stage2 --run runs/product_01
~~~

Stage 1에서 고정한 조건으로 부모와 같은 시장을 재생합니다. 각 거래일 현재 상태에서 부모가 앞으로 거래한다고 가정한 조건부 경로로 후보를 구하고, 별도 내부 난수로 검사합니다. 시장 경로가 같아도 매매 결정이 달라지므로 교정 전략은 자기 현금과 보유량을 계속 갱신합니다. **학습한 망은 바꾸지 않습니다.** 정규 평가의 내부 경로 설정은 8,192개이며 이 단계가 보통 가장 오래 걸립니다.

GPU가 두 장 이상인 한 서버에서는 위 단일 장치 명령 대신 아래처럼 한 번 실행할 수 있습니다. 여러 터미널에서 같은 폴더를 동시에 실행하지 마세요.

~~~bash
python3 -B -m scripts.pipeline stage2 --run runs/product_01 --devices cuda:0 cuda:1
~~~

묶음 번호를 장치별로 나누고, 지정한 각 GPU에 모델 사본을 올립니다. 외부 표본 수와 경로 번호는 유지됩니다. 기본 16경로씩 총 63묶음이며 마지막은 8경로입니다. 각 GPU가 표시하는 번호는 해당 묶음의 번호입니다. 전체 완료 수는 `status`에서 확인합니다.

### 결과 종합과 시각화 · GPU가 필요 없습니다

~~~bash
python3 -B -m scripts.pipeline report --run runs/product_01
~~~

`report`는 아래 두 명령을 차례대로 실행한 것과 같습니다. 이미 집계했다면 두 번째 줄만 실행하면 됩니다. `all` 완료 후에도 `report`, `aggregate`, `plot` 중 필요한 명령만 다시 실행할 수 있습니다. 부모 학습과 교정은 다시 실행되지 않습니다.

~~~bash
python3 -B -m scripts.pipeline aggregate --run runs/product_01
python3 -B -m scripts.pipeline plot --run runs/product_01
~~~

| `runs/product_01/report/` 아래 파일 | 활용 방법 |
|---|---|
| `summary.csv`, `metrics.json` | 전략별 평균 손익과 HE-MSE, HE-CVaR99 등 확인 |
| `paths.csv` | 같은 경로의 무헤지 `none`, 부모 `ens`, 교정 `weighted` 손익을 나란히 확인 |
| `ledger.npz`, `aggregate.json` | 그림을 다시 그릴 때 사용하는 통합 원장과 지문 |
| `index.html` | 브라우저에서 산점도와 확대·전체 손익 분포를 전환 |
| `figures/terminal_scatter.svg` | 발표용 산점도 |
| `figures/pnl_distribution.svg`, `figures/pnl_distribution_full.svg` | 헤지 전략 확대 분포와 무헤지를 포함한 전체 분포 |

집계는 경로 번호와 상환 사건이 일치하는지 확인한 뒤 전체 손익에서 다시 계산합니다. 예를 들어 1,000경로의 CVaR99는 가장 큰 손실 10개의 평균입니다. 묶음별 CVaR를 평균하지 않습니다. `plot`은 집계 원장에서 그림과 HTML을 다시 만들며 기존 CSV를 덮어쓰지 않습니다.

## 4. 퇴근하거나 서버를 재시작해야 할 때

**중단할 때** 실행 터미널에서 Ctrl+C를 한 번 누르고 프로세스가 끝날 때까지 기다리세요. 갑자기 종료됐어도 파일이 남아 있다면 다음과 같이 확인합니다. 다른 터미널에서 실행 중에도 `status`로 조회할 수 있습니다.

~~~bash
python3 -B -m scripts.pipeline status --run runs/product_01
~~~

| 상태 | 다음에 할 일 |
|---|---|
| 실행 중 | 현재 프로세스가 작업하고 있습니다. 같은 폴더에 두 번째 작업을 시작하지 않습니다. |
| 잠금 없음, `incomplete` 또는 미완료 단계명 | 아래 `resume`으로 중단한 명령을 이어갑니다. |
| `stage1_done` | 단계별 실행이라면 부모 결과 확인 후 원할 때 `stage2`를 실행합니다. |
| `stage2_done` | 단계별 실행이라면 `report` 또는 `aggregate`를 실행합니다. |
| `aggregate_done` | `aggregate`만 실행했다면 `plot`을 실행합니다. |
| `complete` | `report/index.html`을 엽니다. 그림을 새로 만들려면 `plot`을 실행합니다. |

~~~bash
python3 -B -m scripts.pipeline resume --run runs/product_01
~~~

**재개 후 어디까지 진행되는지는 처음 실행한 명령으로 정해집니다.** 입력 파일이나 시드는 다시 지정하지 마세요.

| 중단한 명령 | `resume`이 마치는 범위 |
|---|---|
| `all` | 마지막으로 저장된 지점부터 남은 단계 전체를 거쳐 보고서까지 만듭니다. |
| `stage1` 또는 `stage2` | 중단된 한 단계만 마칩니다. 다음 단계는 직접 시작합니다. |
| `report` | 집계와 시각화 중 남은 작업을 마칩니다. 집계가 끝났다면 그림만 만듭니다. |
| `aggregate` 또는 `plot` | 중단한 집계 또는 그림 생성만 마칩니다. |

- 학습은 첫 갱신, 통상 25회 갱신마다, 검증 등 체크포인트를 저장한 지점부터 복원합니다. 마지막 저장 이후의 갱신이나 아직 확정하지 않은 가격·검증 계산은 다시 할 수 있습니다.
- 평가는 완료된 경로 묶음을 검사하고 건너뜁니다. 교정 중인 묶음은 주문 결정 8회마다 저장합니다. 재개 시 저장한 결정을 순서대로 적용해 계정을 복원하고, 마지막 저장 이후의 결정부터 다시 탐색합니다. 한 거래일의 내부 탐색 도중까지 저장하지는 않습니다.
- 장치 수와 소프트웨어 환경을 유지하면 수치 차이를 줄일 수 있습니다. 계정 복원 시 저장된 상태와 값이 다르면 계산을 멈춥니다.
- 입력, 시드, 표본, 가중치나 완료 묶음이 바뀌었다는 오류가 나오면 임의로 수정한 파일 대신 원본 사본을 복원하세요. 실험 조건 자체를 바꿀 때는 새 폴더로 Stage 1부터 시작합니다.
- 정규 기본값은 `--paths 1000 --inner 8192 --outer 16 --q 2 --chunk 2048`입니다. 이 설정과 `--seed`는 새 실험을 시작하는 `all` 또는 `stage1`에서 지정합니다. 외부 경로·외부 묶음은 양의 짝수, 내부 경로는 4 이상 짝수입니다. 장치별 묶음을 줄여야 한다면 새 실험을 시작하기 전에 정합니다.

## 5. 구버전을 사용 중이거나 발표 결과를 확인하는 경우

- 기존 `scripts.new_product`로 만든 `run.json`이 있는 실행 폴더는 `resume --run 폴더`로 기존 일괄 동작을 마칩니다. 원래 결과는 `evaluation/`에 남습니다. 완료 후 `report --run 폴더`로 별도의 `report/`를 만들 수 있습니다. 이전 버전에서 저장하지 않은 중간 주문은 다시 계산해야 합니다.
- `python -m els train`으로 만든 모델 폴더만 있다면 기존 `els evaluate` 명령을 사용합니다. 별도 시드와 외부 표본으로 만든 모델을 임의로 새 실행 폴더에 섞지 않습니다.
- **대표 8종 발표 자료**는 [재현 절차](REPRODUCTION.md)를 따릅니다. `parents`는 저장한 모델 평가, `verified`는 저장한 주문 재결산입니다. 매일 교정 후보를 새로 탐색하는 `full`은 중단 후 같은 명령에 `--resume`을 붙입니다. `scripts.reproduce resume`은 배포 원장의 누락 주문을 복원하는 과거 진단 명령입니다.
- 개발자가 실행 경계를 찾을 때는 [명령 처리](../scripts/pipeline.py), [학습·교정](../els/stages.py), [주문 복구](../els/journal.py), [집계·그림](../els/staged_results.py)을 참조하세요.

구버전 `scripts.new_product`의 **완료 폴더**에서 보고서를 따로 생성하다 중단한 경우에는 해당 보고서 명령을 다시 실행하세요. 이 경우 기존 완료 기록을 유지합니다.
