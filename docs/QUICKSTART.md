# 새 상품 실행 가이드

**Linux 서버에서 4스타 리자드 노KI 예제로 시작합니다.** 아래 명령은 터미널의 Bash에서 단계별로 실행하세요. 첫 실습은 예제 값을 그대로 사용하세요. 실제 상품을 등록할 때는 3단계에서 계약과 시장을 바꾸고, 7단계에서도 해당 상품의 날짜와 종가를 사용합니다.

| 하려는 일 | 입력할 곳 | 결과를 볼 곳 |
|---|---|---|
| 새 상품 등록과 학습 | `runs/my_product.yaml` | `runs/product_01/run.json` |
| 모의 헤징 성과 확인 | 5단계가 끝나면 자동 생성 | `runs/product_01/evaluation/index.html` |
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
ls scripts/new_product.py examples/four_star.yaml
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

먼저 짧은 교육용 계약으로 가격 계산부터 학습·교정·평가까지 연결되는지 검사하세요. 기본 장치는 CPU입니다.

```bash
python3 -B -m scripts.new_product \
  runs/my_product.yaml \
  --smoke \
  --output runs/product_test_01
```

터미널에 `평가 · 16/16`이 표시되고 `runs/product_test_01/evaluation/index.html`이 생성되면 완료입니다. 이 결과는 연결 확인용입니다. 정규 성과를 판단할 때는 5단계 결과를 사용합니다.

> **다시 실행할 때**　`--output`에는 아직 존재하지 않는 폴더를 지정하세요. 이전 실행이 중단됐거나 폴더가 비어 있어도 새 이름이 필요합니다. 예를 들어 `product_test_02`로 바꾸면 됩니다. 기존 폴더를 지울 필요가 없습니다.

## 5. 정규 학습과 평가 실행

사용 권한이 있는 GPU를 확인한 뒤 실행하세요. `cuda:0`은 현재 프로세스에서 보이는 첫 번째 GPU입니다. 장시간 실행하므로 서버의 작업 관리 환경을 사용하세요.

```bash
python3 -B -m scripts.new_product \
  runs/my_product.yaml \
  --full \
  --device cuda:0 \
  --output runs/product_01
```

초기 프리미엄을 MC 262,144경로로 한 번 계산하고, 최소분산 앵커와 잔차망 5개를 새로 학습합니다. 5시드 앙상블의 교정 임계값을 산출한 후 무헤지·Residual DH·Weighted BGDH를 **새 공통 1,000경로**에서 평가합니다. `--seed`를 생략하면 실행마다 새 마스터 시드를 생성해 `run.json`에 기록합니다.

기존 발표자료의 2,000경로는 [대표상품 재현 절차](REPRODUCTION.md)를 사용하세요. 직접 지정한 초기 가격이나 가격팀 견적을 사용하려면 [별도 가격 연동 절차](OPERATIONS.md)를 참고하세요.

## 6. 결과 확인

```bash
cat runs/product_01/evaluation/summary.csv
```

| 결과 파일 | 확인할 내용 |
|---|---|
| `runs/product_01/run.json` | 진행 상태, 실행 환경, 시드. 정상 종료 시 `status`가 `complete` |
| `runs/product_01/contract.yaml` | 해당 실행에 사용한 계약과 시장 입력 사본 |
| `runs/product_01/model/issuance_price.json` | 발행 프리미엄과 표준오차 |
| `runs/product_01/evaluation/summary.csv` | 전략별 MSE, CVaR99, 평균 손익, 비용 |
| `runs/product_01/evaluation/index.html` | 성과표와 손익 그림 |

SSH로 접속했다면 파일 전송 도구로 `evaluation` 폴더를 PC에 내려받아 `index.html`을 브라우저로 여세요. 이 화면은 실행 결과를 조회하는 용도입니다.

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

---

[신규 상품 학습 안내서](NEW_PRODUCT.md) · [상품 및 시장 입력 안내서](INPUTS.md) · [일별 헤징 운용 안내서](OPERATIONS.md) · [저장소 홈](https://github.com/shna00/SKKU-ELS-Hedging)
