# 새 상품 실행 가이드

**Linux 서버에서 4스타 리자드 노KI 예제로 시작합니다.** 아래 명령은 터미널의 Bash에서 단계별로 실행하세요. 첫 실습은 예제 값을 그대로 사용하세요. 실제 상품을 등록할 때는 3단계에서 계약과 시장을 바꾸고, 7단계에서도 해당 상품의 날짜와 종가를 사용합니다.

| 하려는 일 | 입력할 곳 | 결과를 볼 곳 |
|---|---|---|
| 학습부터 보고서까지 자동 실행 | 5단계의 `all` 실행 | `runs/product_01/report/index.html` |
| 상품 등록·부모 학습 | `runs/my_product.yaml`을 준비한 뒤 5단계의 Stage 1 실행 | `runs/product_01/stage1/index.html` |
| 교정 실행 | 5단계의 Stage 2 실행 | `runs/product_01/stage2/blocks/` |
| 성과표와 손익 그림 | 6단계의 `report` 실행 | `runs/product_01/report/index.html` |
| 중단된 계산 이어가기 | `status`로 확인하고 `resume` 실행 | [단계별 저장과 재개](STAGES.md) |
| 오늘의 매매 수량 조회 | `runs/today.json` | 터미널의 `target`, `order`, `estimated_fee` |

[최신 ZIP](https://github.com/shna00/SKKU-ELS-Hedging/archive/refs/heads/main.zip) · [환경 설치](INSTALL.md) · [기존 8종의 2,000경로 재현](REPRODUCTION.md)

## 1. 프로그램 폴더로 이동

최신 ZIP 전체를 압축 해제하세요. 아래는 작업 폴더가 `~/els-shna5-01`이고 그 안의 `go/lib`에 Python 라이브러리가 설치된 경우입니다. 다른 서버에서는 첫 줄을 바꾸세요. 별도 가상환경을 사용한다면 그 환경을 활성화하고 `export` 줄은 건너뜁니다.

```bash
cd ~/els-shna5-01
export PYTHONPATH="$PWD/go/lib"
cd SKKU-ELS-Hedging-main
```

다음 명령으로 환경을 점검합니다. `scripts`와 `examples` 폴더가 보이고, 마지막 줄에 Python 패키지 버전과 CUDA 사용 가능 여부가 표시되면 됩니다.

```bash
ls scripts/pipeline.py examples/four_star.yaml
python3 -B -c 'import numpy, torch, yaml; print(numpy.__version__, torch.__version__, "CUDA", torch.cuda.is_available())'
```

`CUDA False`여도 4단계 CPU 실습을 할 수 있습니다. `ModuleNotFoundError`가 나오면 [설치 안내](INSTALL.md)의 Linux 환경을 확인하세요. 이후 명령은 모두 이 프로젝트 폴더에서 실행합니다.

## 2. 새 상품 입력 파일 만들기

[4스타 입력 예시](../examples/four_star.yaml)를 복사합니다. 원본 예시, 기존 모델과 난수 파일은 그대로 보관하세요.

```bash
mkdir -p runs
cp -n examples/four_star.yaml runs/my_product.yaml
```

`-n`은 같은 이름의 입력 파일이 있으면 덮어쓰지 않습니다. 다른 상품을 추가할 때는 입력 파일과 결과 폴더에 각각 새 이름을 사용하세요. [1스타](../examples/one_star.yaml) · [2스타 KI](../examples/two_star.yaml) · [3스타 실제 계약 예시](../config/11690.yaml)

## 3. 상품 조건 수정

```bash
nano runs/my_product.yaml
```

`nano`에서 저장하려면 **Ctrl+O → Enter**, 종료하려면 **Ctrl+X**를 누르세요. 들여쓰기는 공백으로 유지합니다.

| 입력 항목 | YAML 위치 | 입력 기준 |
|---|---|---|
| 상품명·발행일·원금 | `product.name`, `issue_date`, `notional` | 상품명과 실제 발행일, 계약 전체 원금 |
| 기초자산과 기준가격 | `market.assets`, `product.reference_prices`, `market.issue_closes` | 자산 순서에 맞춰 약관상 최초기준가격과 발행일 종가를 각각 입력 |
| 조기상환과 만기 | `product.schedule` | 회차별 평가일 `date`, 지급일 `payment_date`, 정규 기준 `barrier`, 원금 포함 지급액 `amount`. 마지막 행이 만기 |
| KI·리자드 | `product.ki_barrier`, 회차별 `lizard_barrier`와 `lizard_amount` | KI 50%는 `0.50`, 노KI는 `null`. 리자드 조건과 지급액은 쌍으로 입력 |
| 시장 모수 | `market.sigma`, `q`, `corr`, `zero_curve` | 연율 변동성 20%는 `0.20`. 연속 배당률·상관행렬·최종 지급일까지의 금리곡선 입력 |
| 관측일과 거래일 | `calendar.dates`, `open_masks`, `hedge_days` | 실제 계약은 시장별 개장일과 공동 거래일을 반영. 달력을 생략하면 교육용 평일 기준 |
| 시장 전망 | `forecast` | 예제의 날짜·변동성 전망도 확인. 전망이 없으면 `forecast: []`로 교체 |
| 거래비용·보유량 한도 | `trading.proportional_cost_bps`, `trading.position_limit` | 편도 3bp는 `3`. 보유량 한도는 발행일 가격을 100으로 맞춘 자산별 수량 |
| 학습 가중치 | `training.lambda` | 대표상품 실험은 `1.15` |

**예제의 거래비용과 한도는 자산별로 다릅니다.** 모든 자산에 편도 3bp, 한도 ±48을 적용하려면 기존 `trading`과 `training` 구역을 아래 내용으로 교체하세요. 같은 항목을 중복해서 추가하지 마세요.

```yaml
trading:
  proportional_cost_bps: 3
  position_limit: 48
training:
  lambda: 1.15
```

상환액은 액면 100 기준입니다. 원금 100과 쿠폰 2.6을 합하면 `amount: 102.6`입니다. 발행일을 바꾸면 평가일·지급일·거래 달력·전망 기준일도 함께 확인하세요. [상품 및 시장 입력 안내서](INPUTS.md)

## 4. 소규모 실행 확인

CPU에서 짧은 교육용 계약으로 확인합니다. 3단계에서 실제 장기 상품으로 바꿨다면 아래 명령의 `runs/my_product.yaml` 자리에 `examples/four_star.yaml`을 사용하세요. `all`은 학습과 교정을 거쳐 보고서까지 만듭니다.

```bash
python3 -B -m scripts.pipeline all runs/my_product.yaml --smoke --run runs/product_test_01
```

`runs/product_test_01/report/index.html`에 무헤지·부모·교정의 세 행이 표시되면 연결 확인이 끝납니다. 이 예제는 16경로로 실행하므로 성능을 판단할 때는 5단계를 사용하세요.

> 처음 시작할 때는 아직 없는 폴더를 지정하세요. 새 실험에는 새 이름을 붙이고, 중단된 실험에는 아래의 `resume`을 사용합니다. CPU 실습과 정식 학습의 폴더를 구분하세요.

## 5. 정규 학습과 평가 실행

**아래 두 방식 중 하나만 선택하세요.** `cuda:0`은 현재 프로세스에서 보이는 첫 번째 GPU입니다. `all`과 `stage1`은 새 폴더에서 시작하며, `--seed`를 생략하면 새 마스터 시드를 뽑아 기록합니다. 시드를 직접 정하려면 첫 명령에 `--seed 20261230`처럼 정수를 추가하세요.

**방법 A · 한 번에 보고서까지 만들기**

```bash
python3 -B -m scripts.pipeline all runs/my_product.yaml \
  --run runs/product_01 --full --device cuda:0
```

이 명령을 실행했다면 아래 방법 B는 건너뜁니다. Stage 1이 끝나는 대로 `runs/product_01/stage1/index.html`에서 부모 성과를 확인할 수 있습니다. 이후 교정과 보고서 생성이 자동으로 이어집니다.

GPU 두 장으로 교정을 나눠 계산하려면 위 명령 끝에 `--devices cuda:0 cuda:1`을 추가하세요. 부모 학습에는 `--device`에 지정한 한 장을 씁니다. `--devices`만 지정하면 목록의 첫 장에서 학습합니다.

**방법 B · 부모 결과를 확인한 뒤 직접 교정 시작하기**

아래 명령은 Stage 1에서 부모를 평가하고 종료합니다.

```bash
python3 -B -m scripts.pipeline stage1 runs/my_product.yaml \
  --run runs/product_01 --full --device cuda:0
```

두 방식 모두 Stage 1에서 발행일 프리미엄을 MC 262,144경로로 계산한 뒤 최소분산 앵커와 잔차망 5개를 학습합니다. 앙상블의 교정 임계값도 이때 정합니다.

```bash
cat runs/product_01/stage1/summary.csv
```

여기까지 실행하면 `runs/product_01/stage1/index.html`에서 무헤지와 5시드 앙상블을 비교할 수 있습니다. 부모 성과만 확인할 때는 여기서 마칩니다.

**Stage 2에서 Weighted BGDH만 계산합니다.** Stage 1에서 저장한 부모 가중치를 불러오고, 부모 평가 때와 동일한 외부 1,000경로를 사용합니다. 실행 시간이 가장 긴 구간이므로 교정이 필요할 때 시작하세요.

```bash
python3 -B -m scripts.pipeline stage2 --run runs/product_01
```

**상태 확인과 중단 복구**

계산 중 다른 터미널에서 같은 서버 환경과 저장소 폴더로 이동한 뒤 첫 명령으로 상태를 확인할 수 있습니다. 중단하려면 계산 중인 터미널에서 **Ctrl+C**를 누르세요. 둘째 명령은 프로세스가 종료된 뒤 다시 시작할 때만 사용합니다.

```bash
python3 -B -m scripts.pipeline status --run runs/product_01
python3 -B -m scripts.pipeline resume --run runs/product_01
```

재개할 때 입력 파일이나 시드를 다시 지정하지 않습니다.

- 방법 A의 `all`이 중단됐다면 `resume`이 남은 계산과 보고서 생성을 마칩니다.
- 방법 B의 `stage1` 또는 `stage2`가 중단됐다면 `resume`은 그 단계만 마칩니다. 이후 직접 다음 명령을 실행하세요.
- `report` 실행 중 멈추면 `resume`이 집계와 시각화 중 남은 부분을 마칩니다. [저장 시점과 복구 요령](STAGES.md)

기존 발표자료의 2,000경로는 [대표상품 재현 절차](REPRODUCTION.md)를 사용하세요. 직접 지정한 초기 가격이나 가격팀 견적을 사용하려면 [별도 가격 연동 절차](OPERATIONS.md)를 참고하세요.

## 6. 결과 확인

방법 A에서는 보고서가 자동으로 만들어집니다. 방법 B에서는 Stage 2 종료 후 아래 명령으로 두 단계의 결과를 모아 성과표와 그림을 만드세요. 보고서를 다시 만들 때도 사용할 수 있으며 학습과 교정은 반복하지 않습니다.

```bash
python3 -B -m scripts.pipeline report --run runs/product_01
```

두 방식 모두 다음 명령으로 최종 성과표를 확인할 수 있습니다.

```bash
cat runs/product_01/report/summary.csv
```

| 결과 파일 | 확인할 내용 |
|---|---|
| `runs/product_01/run.json` | 실행 상태, 환경, 시드 |
| `runs/product_01/contract.yaml` | 실행에 사용한 계약과 시장 입력 사본 |
| `runs/product_01/model/issuance_price.json` | 발행 프리미엄과 표준오차 |
| `runs/product_01/report/summary.csv` | 전략별 MSE, CVaR99, 평균 손익, 비용 |
| `runs/product_01/report/paths.csv` | 같은 경로에서 비교한 전략별 손익 |
| `runs/product_01/report/index.html` | 성과표와 손익 그림 |
| `runs/product_01/report/figures/` | 발표에 사용할 SVG 산점도와 확대·전체 손익 분포 |

SSH로 접속했다면 `report` 폴더를 PC에 내려받아 `index.html`을 브라우저로 여세요. 이 화면은 실행 결과를 조회하는 용도입니다.

숫자부터 확인하고 그림은 나중에 만들려면 위 `report` 명령 대신 아래 두 명령을 순서대로 사용합니다. `all`이 끝난 뒤 그림만 다시 만들 때는 둘째 줄만 실행합니다.

```bash
python3 -B -m scripts.pipeline aggregate --run runs/product_01
python3 -B -m scripts.pipeline plot --run runs/product_01
```

## 7. 일별 헤징 수량 조회

학습을 마친 상품의 **관측일과 원시 종가**를 넣습니다. 아래는 4스타 예제 그대로 학습했을 때의 첫날입니다. 다른 상품에서는 `contract.yaml`의 발행일과 `market.issue_closes`로 바꾸세요. 첫날 종가가 발행일 입력과 다르면 실행이 중단됩니다.

```bash
nano runs/today.json
```

아래 JSON만 파일에 저장합니다. 종가의 순서는 `market.assets`와 같아야 합니다.

```json
{
  "date": "2026-01-05",
  "closes": [100, 130, 95, 160]
}
```

다음 명령으로 오늘의 권장 매매량을 조회합니다.

```bash
python3 -B -m els daily \
  runs/product_01/contract.yaml \
  --model runs/product_01/model \
  --account runs/product_01/account.json \
  --observation runs/today.json \
  --strategy weighted \
  --device cuda:0
```

| 터미널 출력 | 의미 |
|---|---|
| `worst`, `ki`, `eligible` | 현재 최저 성과비율, KI 발생 여부, 리자드 자격 |
| `inventory` → `target` | 거래 전 보유량 → 권장 보유량 |
| **`order`** | 목표에서 기존 수량을 뺀 매매량. 양수는 매수, 음수는 매도, 0은 유지 |
| `action`, `estimated_fee` | 선택한 행동과 액면 100당 예상 거래비용 |

**조회만으로 주문이 전송되거나 장부가 갱신되지는 않습니다.** 첫 조회 후 `account.json`이 없어도 정상입니다. `order`는 정규화 수량이며 선물 계약 수와 다릅니다.

다음 날로 넘어가려면 같은 날짜와 종가에 실제 체결 또는 미체결 정보를 추가하고 위 명령을 다시 실행해 장부에 기록하세요. 상품과 전략마다 장부를 구분하세요. 상환이 확정되면 전량 청산을 확인합니다. [체결 입력 · 미체결 처리 · 지급일 정산](OPERATIONS.md)

<details>
<summary><strong>GPU 학습 전에 4단계 CPU 예제로 조회까지 시험하기</strong></summary>

4단계에서 수정하지 않은 4스타 단기 계약을 사용하고 위 예시의 `runs/today.json`을 저장한 경우에만 그대로 실행하세요. 정규 학습 장부와 분리해 내부 64경로로 시험합니다.

```bash
python3 -B -m els daily \
  runs/product_test_01/contract.yaml \
  --model runs/product_test_01/model \
  --account runs/product_test_01/account.json \
  --observation runs/today.json \
  --strategy weighted --device cpu --inner 64 --chunk 64
```

</details>

### 기존 일괄 실행 방식이 필요한 경우

예전 작업 절차를 유지하는 경우에만 아래 명령 중 하나를 선택합니다. `scripts.new_product`는 한 번에 실행해 `evaluation/index.html`까지 만들며 이미 사용한 폴더를 다시 열지 않습니다. 중단한 일괄 실행을 복구하거나 보관한 일괄 실행의 그림을 다시 만들려면 [기존 폴더 사용법](NEW_PRODUCT.md)을 참고하세요.

```bash
python3 -B -m scripts.new_product runs/my_product.yaml --smoke --output runs/legacy_test_01
python3 -B -m scripts.new_product runs/my_product.yaml --full --device cuda:0 --output runs/legacy_product_01
```

---

[신규 상품 학습 안내서](NEW_PRODUCT.md) · [상품 및 시장 입력 안내서](INPUTS.md) · [일별 헤징 운용 안내서](OPERATIONS.md) · [저장소 홈](https://github.com/shna00/SKKU-ELS-Hedging)
