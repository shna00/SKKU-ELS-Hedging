# 발행·체결·상환 운영 안내

## 1. 발행 전에 준비할 네 가지

1. 약관의 회차별 평가일과 지급일을 분리해 입력합니다. 기준가격이 발행일 종가와 다른 경우 두 가격을 모두 보존합니다.
2. 발행일에 실제로 알 수 있는 시장 스냅샷을 정합니다. 만기 지급일까지 할인곡선이 이어져야 합니다. 당일 이후에 발표된 수정 자료를 소급해 넣지 않습니다.
3. 거래비용 단위는 편도 bp입니다. 3은 0.03%입니다. 보유 한도는 발행일 가격을 100으로 맞춘 자산 수량입니다.
4. 발행일 자본을 한 번 정합니다. 위험중립 MC가 기본이며, 직접 입력과 외부 견적 중 하나도 선택할 수 있습니다. 모의실험의 모든 전략에 같은 자본을 넣습니다.

## 대표상품 첫 주문 조회

기존 가중치로 첫 주문을 조회하려면 아래처럼 실행합니다. 조회만으로 현금이나 보유량은 변하지 않습니다.

~~~python
from els.hedging import Hedger

desk = Hedger.representative("11690", strategy="ens")
row = desk.recommend(desk.next_date, list(desk.m.issue_closes))
print(row["action"], row["target"])
~~~

`strategy="ens"`는 5시드 부모의 제안입니다. `strategy="weighted"`는 같은 상태에서 내부 모의계산을 추가합니다. 모델 선택 시 `"11690"` 자리에 26900, 7589, 27232, 2599, 22879, 7179, 27969 중 하나를 문자열로 넣어도 됩니다.

`checkpoints/<회차>`는 보관용입니다. `els daily`와 `els evaluate`의 `--model`은 `training.json`이 있는 `demo` 또는 `train`의 출력 폴더를 받습니다. 교육용 2자산 계약은 아래 3절과 같은 `runs/demo-model`을 사용합니다.

## 2. 가격팀과 연결

발행가를 전달하기 전에 [한양대 가격모형과 대조할 항목](PRICING_HANDOFF.md)을 확인하세요.

코드와 패키지 버전만 맞춰도 지급식이 다를 수 있습니다. KI 미발생, 만기 정규기준 미달, 리자드 우선순위, 실제 지급일, 배당 대용 자산, 할인곡선의 마지막 지점을 대조합니다.

~~~powershell
python -m els request examples/two_star.yaml --output request.json
python -m els price examples/two_star.yaml --quote quote.json
python -m els train examples/two_star.yaml --model runs/quoted --quote quote.json
~~~

가격 제공자가 아래 필드로 `quote.json`을 반환합니다. 숫자는 형식을 보여주는 예시입니다. 요청 ID는 전달받은 요청과 일치해야 합니다. 모형 버전은 비어 있지 않은 문자열로 기재하세요. 가격과 액면, 환산가는 유한한 양수여야 합니다.

~~~json
{
  "request_id": "요청 JSON의 request_id",
  "model_version": "검증에 사용한 가격모형 버전",
  "terms_verified": true,
  "payment_dates_verified": true,
  "price": 991.2,
  "face": 1000
}
~~~

이때 헤지 초기 자본은 \(991.2/1000\times100=99.12\)입니다. 두 확인 필드는 가격 담당자가 실제로 비교한 뒤 넣습니다. 프로그램은 요청 지문·버전·금액·확인 필드를 검사합니다. 다른 팀의 임의 신경망이 모든 약관을 이해하는지 자동으로 검증하지 않습니다. 제공한 외부 모형 가중치는 없으므로 PI-DeepONet 추론 자체는 이 배포본에서 시험하지 않았습니다.

직접 가격을 넣는 경우 `python -m els train examples/two_star.yaml --model runs/manual --premium 99.12`와 같이 사용합니다. 같은 가격으로 평가해야 합니다. 모형 학습 후 `training.json`에 기록된 가격을 고치지 마세요.

## 3. 한 거래일을 처리하는 법

아래 예제는 [짧은 실습](../README.md)의 모델을 사용합니다. `--inner 64`는 실습 전용입니다. 본 실험에서는 8,192를 사용합니다. 모의·실제 장부를 분리하세요.

~~~powershell
python -m els daily examples/two_star.yaml --model runs/demo-model --account runs/account.json --inner 64 --chunk 64 --observation examples/observation.json
python -m els daily examples/two_star.yaml --model runs/demo-model --account runs/account.json --inner 64 --chunk 64 --observation examples/simulate_fill.json
~~~

첫 명령은 조회만 하므로 장부가 바뀌지 않습니다. 둘째는 **예제에서만** 추천 수량이 전량 체결됐다고 가정하고 저장합니다. 같은 날짜를 두 번 반영하면 오류가 납니다.

|필드|의미|
|---|---|
|`closes`|계약에 기록한 자산 순서의 원시 가격. 원시 지수 200을 100으로 미리 바꾸지 않습니다.|
|`inventory`, `target`|체결 전 수량과 목표 보유량. 단위는 액면 100당 정규화 수량입니다.|
|`order`|목표에서 기존 수량을 뺀 부호 있는 매매량. 매수가 양수입니다.|
|`raw_units`|`order × 계약 액면 / 자산별 발행 종가`. 현물 등가 환산값입니다. 실제 선물 계약 수는 승수·환율 검증이 별도로 필요합니다.|
|`execution.signed_quantity`|`order`와 같은 단위의 실제 체결 수량. 원시 체결 수량은 자산별 발행 종가를 곱해 액면으로 나눕니다.|
|`execution.fill_prices`|실제 원시 체결가. 빠지면 당일 종가를 사용합니다.|
|`execution.fee`|액면 100당 실제 총비용. 빠지면 설정한 비용률로 계산합니다.|
|`action`|`hold` 유지, `parent` 부모, `proposal` 수정안, `liquidate` 상환 청산 등입니다.|

다음 날 새 모수로 갱신하되 미체결로 확정하는 입력 예시입니다. 허용된 당일 정보의 작성 시각은 제공자가 관리합니다.

~~~json
{
  "date": "2026-01-06",
  "closes": [199, 248],
  "update": {
    "as_of": "2026-01-06",
    "sigma": [0.235, 0.31],
    "q": [0.015, 0.020],
    "zero_curve": {"tenors": [0.25, 1.0], "rates": [0.032, 0.033]},
    "forecast": []
  },
  "execution": {"signed_quantity": [0, 0], "fee": 0}
}
~~~

제안된 방향·수량 범위 안에서 여러 체결이 발생했다면 자산별 누적 수량과 거래량 가중평균 체결가, 총비용을 한 번 입력합니다. 반대 방향의 거래나 초과 체결이 있으면 처리 전에 대조해야 합니다. 동일 파일의 동시 작성은 피하고 계약·계정·전략별로 별도 파일을 둡니다.

## 4. 매일 반복할 때

- 운용일은 `desk.next_date`입니다. `hedge_days`가 거짓이어도 해당 날짜에 종가를 한 번 넣어야 KI와 리자드 이력이 이어집니다. 휴장 자산은 마지막 유효 가격 등을 회사의 평가 규칙에 맞춰 입력합니다.
- `update`를 생략하면 직전까지 입력한 전망을 유지합니다. `forecast: []`는 예정된 미래 변경을 지웁니다. 직전 구간 이자와 배당을 먼저 확정한 다음 미래 시장을 재구성합니다. 만기 평가일은 미래 거래 구간이 없으므로 `update`를 생략합니다.
- 가중치와 보정 임계값은 그대로 사용합니다. 새 시장으로의 갱신이 항상 재학습과 같은 성능을 내는 것은 아닙니다. 시장 조건이 학습 범위를 크게 벗어나면 새 모형을 따로 검증합니다.
- 일별 입력에서는 당일의 실제 체결을 반영할 수 있지만, 내부 시나리오는 당일 종가에 전량 체결된다고 가정합니다. 다음 날 체결 정책이나 장중 호가 매매는 별도 실험입니다.
- 상환 확정일에는 남은 수량 전부를 청산해야 합니다. 지급일을 맞춰 `{"settle":"2026-01-13"}`처럼 확인합니다. 이미 상환 부채를 차감한 할인 손익을 다시 차감하지 않습니다. `payment_day_balance`는 입력 곡선으로 평가일 현금을 운용했다는 가정의 잔액입니다.

## 5. 예외가 발생하면

잘못된 계약·가격·날짜·모형 지문 오류를 무시하지 마세요. 입력 원본과 마지막 확정 장부를 복구한 뒤 재시도합니다. 체크포인트와 장부의 SHA-256은 우발적 변경 점검용입니다. 보안 인증이나 접근 제어를 대신하지 않습니다. 이 도구는 잔고 조회, 주문 전송, 틱 단위 분할 체결, 동시 계정 조정과 사후 정산 대사를 자동 처리하지 않습니다.

