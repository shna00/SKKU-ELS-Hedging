# 대표 ELS 8종의 할인 손익

실제 발행 약관과 발행 시점의 시장 모수를 사용한 3년 모의실험입니다. 두 회차에서 같은 동결 모델과 교정 설정을 사용하고 시장 난수를 달리했습니다. 손익에는 액면 100당 초기 프리미엄과 거래비용이 반영됩니다.

## Weighted BGDH의 8종 요약

|상품별 표본과 그림|HE-MSE ($²)|상품별 CVaR99 평균 ($)|전체 경로 CVaR99 ($)|CSV|
|---|---:|---:|---:|---|
|[기존 1,000경로](#original)|5.8089|3.0101|3.7212|[상품별](summary.csv) · [8종](aggregate.csv)|
|[신규 1,000경로](#repeat)|5.7332|2.4846|3.2664|[상품별](repeat/summary.csv) · [8종](repeat/aggregate.csv)|
|[누적 2,000경로](#combined)|5.7711|2.7521|3.4954|[상품별](combined/summary.csv) · [8종](combined/aggregate.csv)|

누적 성과는 상품별 두 회차의 손익을 연결한 뒤 다시 계산했습니다. 상품별 CVaR99 평균은 각 상품의 손실 상위 20경로 평균을 8종에 걸쳐 평균한 값입니다. 전체 경로 CVaR99는 16,000개 손익 중 손실이 가장 큰 160개를 평균한 값입니다.

**산점도**의 가로축은 상환 평가일에 최초 가격 대비 비율이 가장 낮은 자산의 비율입니다. 왼쪽에는 무헤지와 두 헤지 전략의 모든 경로가 표시됩니다. 오른쪽 **분포도**는 두 헤지 전략의 할인 손익을 −3부터 +2까지 40개 구간으로 비교합니다. 그림 아래에 구간 밖 경로 수도 표시했습니다.

ZIP을 모두 푼 후 `results/reference/index.html`을 브라우저로 열고 표본을 선택하세요. **모든 전략 · 전체 범위**로 바꾸면 무헤지와 꼬리손익까지 볼 수 있습니다. GPU 없이 프로젝트 최상위에서 `python -B -m els.report`를 실행하면 저장 원장으로 HTML 3개, CSV 6개와 SVG 24장을 다시 만듭니다.

<a id="original"></a>

## 기존 1,000경로

[상품별 CSV](summary.csv) · [8종 요약 CSV](aggregate.csv) · [기존](#original) · [신규](#repeat) · [누적](#combined)

![한국투자증권 11690회 · 스텝다운 KI · 기존 1,000경로](figures/11690.svg)

![삼성증권 26900회 · 스텝다운 노KI · 기존 1,000경로](figures/26900.svg)

![KB증권 7589회 · 리자드 KI · 기존 1,000경로](figures/7589.svg)

![미래에셋대우 27232회 · 리자드 노KI · 기존 1,000경로](figures/27232.svg)

![메리츠증권 2599회 · 스텝다운 KI · 기존 1,000경로](figures/2599.svg)

![삼성증권 22879회 · 스텝다운 노KI · 기존 1,000경로](figures/22879.svg)

![KB증권 7179회 · 리자드 KI · 기존 1,000경로](figures/7179.svg)

![미래에셋대우 27969회 · 리자드 노KI · 기존 1,000경로](figures/27969.svg)

<a id="repeat"></a>

## 신규 1,000경로

[상품별 CSV](repeat/summary.csv) · [8종 요약 CSV](repeat/aggregate.csv) · [기존](#original) · [신규](#repeat) · [누적](#combined)

![한국투자증권 11690회 · 스텝다운 KI · 신규 1,000경로](repeat/figures/11690.svg)

![삼성증권 26900회 · 스텝다운 노KI · 신규 1,000경로](repeat/figures/26900.svg)

![KB증권 7589회 · 리자드 KI · 신규 1,000경로](repeat/figures/7589.svg)

![미래에셋대우 27232회 · 리자드 노KI · 신규 1,000경로](repeat/figures/27232.svg)

![메리츠증권 2599회 · 스텝다운 KI · 신규 1,000경로](repeat/figures/2599.svg)

![삼성증권 22879회 · 스텝다운 노KI · 신규 1,000경로](repeat/figures/22879.svg)

![KB증권 7179회 · 리자드 KI · 신규 1,000경로](repeat/figures/7179.svg)

![미래에셋대우 27969회 · 리자드 노KI · 신규 1,000경로](repeat/figures/27969.svg)

<a id="combined"></a>

## 누적 2,000경로

[상품별 CSV](combined/summary.csv) · [8종 요약 CSV](combined/aggregate.csv) · [기존](#original) · [신규](#repeat) · [누적](#combined)

![한국투자증권 11690회 · 스텝다운 KI · 누적 2,000경로](combined/figures/11690.svg)

![삼성증권 26900회 · 스텝다운 노KI · 누적 2,000경로](combined/figures/26900.svg)

![KB증권 7589회 · 리자드 KI · 누적 2,000경로](combined/figures/7589.svg)

![미래에셋대우 27232회 · 리자드 노KI · 누적 2,000경로](combined/figures/27232.svg)

![메리츠증권 2599회 · 스텝다운 KI · 누적 2,000경로](combined/figures/2599.svg)

![삼성증권 22879회 · 스텝다운 노KI · 누적 2,000경로](combined/figures/22879.svg)

![KB증권 7179회 · 리자드 KI · 누적 2,000경로](combined/figures/7179.svg)

![미래에셋대우 27969회 · 리자드 노KI · 누적 2,000경로](combined/figures/27969.svg)
