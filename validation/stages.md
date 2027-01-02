# 단계 분리와 중단 복구 검증

**일괄 실행 추가판**　[자동 실행과 단계별 실행의 결과 및 재개 검증](all.md)

[실행 안내](../docs/STAGES.md) · [변경 전의 코드](https://github.com/shna00/SKKU-ELS-Hedging/tree/4be7d2f0ecf28c9fa18f90ca6f1435d2370417d2) · [파일별 대조](stages_diff.md) · [연구 원본과 대조](comparison.md)

## 같은 계산이 유지되었나요?

비교 기준은 직전 배포본 `4be7d2f`입니다. 기준본을 별도 폴더에 추출했습니다. 같은 환경 안에서 구버전의 `scripts.new_product`와 이번 `scripts.pipeline`을 비교했습니다. 학습·가격·교정의 수식, 평가 경로 수와 난수 생성 규칙을 유지했습니다.

| 같은 장치에서 비교한 예제 | 모델 수 | 가중치 텐서 | 원장 배열 | 가중치와 원장 최대 절대차 | CSV·HTML·JSON |
|---|---:|---:|---:|---:|---|
| 2스타 CPU | 6 | 88 | 33 | 0 | 바이트 일치 |
| 4스타 CPU | 6 | 88 | 33 | 0 | 바이트 일치 |
| 4스타 RTX 5090 | 6 | 88 | 33 | 0 | 바이트 일치 |

세 시험 모두 `--smoke --seed 20261230`, 외부 16경로, 내부 64경로입니다. 발행가와 두 임계값도 일치했습니다. CPU와 GPU의 결과를 서로 대조한 표는 아닙니다. [장치별 환경과 결과 지문](stages_parity.json)

## 3년물 8종은 어떤 검사를 했나요?

기존·추가 각각 1,000경로를 대상으로 CPU에서 두 버전의 `parents` 및 `verified`를 실행했습니다. **128건의 부모·비교 전략과 16건의 저장 주문 재결산**에서 실행 시간 외 모든 검증 필드가 같았습니다. 두 버전에서 재생성한 보고서는 배포본의 CSV 6개, HTML 3개, SVG 24개, Markdown 1개와 모두 일치했습니다. [대표상품 대조 기록](stages_representative.json)

아래 오른쪽 두 열은 별도로 **종전 GPU 원장**과 이번 CPU 재계산을 비교한 수치입니다. 두 버전의 CPU 대조에는 없던 작은 차이가 있으며 기존 검증 기준 안에 들었습니다.

| 구분 | 분리 전후 CPU 검산 수치 최대차 | 저장 원장 대비 MSE 최대차 | 저장 원장 대비 CVaR99 최대차 |
|---|---:|---:|---:|
| 부모·비교 128건 | 0 | 0.00000435 미만 | 0.00000605 미만 |
| Weighted 주문 재결산 16건 | 0 | 0.00000788 미만 | 0.00005926 미만 |

교정 후보를 새로 만드는 로직은 대표 8종의 발행일과 만기 근처에서 총 32개 상태로 별도 실행했습니다. 주문·후보·검사 수치의 최대 차이는 0이었습니다. [시점별 검사 항목과 결과](action_parity.json)

**검증 범위**　대표상품 전 거래일의 후보를 모두 다시 탐색하거나 3년물 48개 모델을 전량 재학습하지 않았습니다. `verified`는 이미 저장된 주문을 같은 시세로 다시 결산합니다. 실제 후보 재탐색을 원하는 경우 [전량 실행과 재개 방법](../docs/REPRODUCTION.md)을 보세요.

검사 중 출력되는 `Previous local-GPU tail diagnostic ... 7 / 8`은 과거 특정 장치에서 일부 주문을 새로 찾은 진단 기록입니다. 이번 단계 분리 검증의 통과 건수는 위 표에 나와 있습니다. 기존 표본과 추가 표본의 저장 주문 재결산은 각각 8종 모두 통과했습니다. [과거 장치 차이와 복구 기록](REPORT.md)

## 중단해도 무엇이 유지되나요?

- [신규 상품 회귀시험](../tests/test_pipeline.py)에서 학습 도중과 실제 교정 도중에 중단을 발생시켰습니다. 체크포인트·저장 주문을 복구한 뒤 연속 실행의 가중치, 지표와 보고서를 대조했습니다. 짧은 예제의 주문 저장 주기는 시험에서만 2회로 줄였습니다. 배포 기본값은 8회입니다.
- [대표상품 복구시험](../tests/test_reference_resume.py)은 8회 저장 경계, 마지막 8경로, 진행 중인 묶음의 복구, 폴더 잠금 및 저장 기록 손상에 대한 처리를 검사합니다.
- 18경로를 8·8·2개로 나눈 두 작업자의 분할과 재개는 CPU에서 시험했습니다. 실제 CUDA 검증은 단일 GPU에서 수행했습니다.
- Python 3.11.18, PyTorch 2.9.1+cu128, NumPy 2.3.0 환경에서 단위·통합 시험 64개가 통과했습니다. 실행 시점의 환경과 장치가 달라지면 계산 순서와 경계 부근의 채택 결과에 차이가 생길 수 있습니다.

## 직접 확인하는 명령

저장소 최상위에서 실행합니다. 검사와 재현을 구별하기 위해 출력 폴더를 따로 지정합니다.

~~~bash
python3 -B scripts/check_delivery.py
python3 -B -m unittest tests.test_pipeline tests.test_reference_resume -v
python3 -B -m scripts.reproduce parents --sample both --device cpu --threads 2 --output runs/check01
python3 -B -m scripts.reproduce verified --sample both --device cpu --threads 2 --output runs/check01
python3 -B -m els.report --output runs/check01/figures
~~~

`check_delivery.py`는 파일 무결성과 저장된 성과를, `unittest`는 중단·복구 동작을 확인합니다. 마지막 명령은 저장소에 포함된 대표 8종의 원장에서 그림을 만듭니다. **새로 등록한 계약**의 세 전략 성과표는 `scripts.pipeline report --run runs/product_01`을 사용하세요.
