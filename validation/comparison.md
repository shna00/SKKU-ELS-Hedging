# 연구 코드와 기술이전 코드의 전수 대조

두 연구본의 모든 Python 파일을 각각 같은 배포본과 비교했습니다. 하위 입력·선정·검사·서버 운영 코드, 빈 파일, 새 실습 도구와 테스트를 포함합니다. 가상환경·빌드 폴더, 데이터·모델, 노트북 및 문서는 Python 파일 집계에서 제외합니다.

한 파일을 여러 번 세지 않도록 분할·통합된 모듈은 가장 가까운 기능을 기준으로 일대일 배치했습니다. 원본 전용은 해당 파일 자체를 이관하지 않았다는 뜻입니다. 동일한 기능이 여러 모듈로 나뉜 경우에는 비고를 함께 확인하세요.

파일 및 구간 지문은 BOM과 개행을 포함한 원시 바이트의 SHA-256입니다. 본문 일치 행은 선두 BOM 및 개행 형식만 제외해 정렬하고 빈 줄·주석·공백을 보존했습니다. 모든 구간은 첫 줄부터 마지막 줄까지 한 번씩 이어지는지 검사했습니다.

**해석 범위**  행 전수 대조로 확인하는 내용은 파일·행 누락과 변경 위치입니다. 수치적 동등성과 전략의 성능은 별도 회귀시험 및 경로 재현 보고서로 확인해야 합니다. 두 비교의 배포본은 동일하므로 줄 수를 더하지 않습니다.

| 연구본 | 원본 파일 / 행 | 배포 파일 / 행 | 일치 본문 행 | 비교 구간 | 양쪽 누락 |
|---|---:|---:|---:|---:|---:|
| els8_ensemble_20261224 | 38 / 4,842 | 59 / 8,682 | 1,515 | 644 | 0 |
| els8_repeat_20261227 | 36 / 4,863 | 59 / 8,682 | 1,494 | 618 | 0 |

배포본에서 `python -B scripts/compare_sources.py --verify`로 배포 소스의 파일·구간 지문과 양쪽 행 번호를 다시 검사할 수 있습니다. [구간별 원본·배포본 지문](comparison.json)은 각 행 범위를 0부터 시작하고 끝 번호를 제외하는 파이썬 슬라이스로 표시합니다. 원본 연구 코드는 포함하지 않았습니다.

## els8_ensemble_20261224

| 원본 | 배포본 | 상태 | 원본 행 | 배포 행 | 일치 행 | 변경 범위 |
|---|---|---|---:|---:|---:|---|
| audit/compare.py | — | 원본 전용 | 50 | 0 | 0 | 연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현 |
| audit/coverage.py | scripts/compare_sources.py | 내용 변경 | 54 | 282 | 1 | 두 연구본과 배포본의 행 구간 및 파일 지문을 기록 |
| audit/probe_fleet.py | — | 원본 전용 | 69 | 0 | 0 | 연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현 |
| bridge.py | — | 원본 전용 | 70 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| correction.py | els/correction.py | 내용 변경 | 197 | 223 | 163 | 동일한 Hard 가중 교정. 상품·상태·날짜·한도 검사와 자산 수 확장 |
| dual_policy.py | els/dual_policy.py | 내용 변경 | 92 | 102 | 80 | A 후보 중복 제거 및 B 독립 단측 검사. 지원하는 가중합 규칙을 명시 |
| engine.py | els/engine.py | 내용 변경 | 301 | 446 | 271 | 시장·계약·당일 체결 원장. 유효 관측일·전망·복수 요율·가변 차원 지원 |
| evaluation.py | els/hedging.py | 내용 변경 | 294 | 236 | 24 | 현금 원장과 주문 운용. 부모 임계값은 training, 재검증은 reproduce에도 분리 |
| fast.py | els/fast.py | 내용 변경 | 139 | 197 | 22 | 무거래구간 일괄 투영 및 비용 포함 손익. 자산·리자드 슬롯·자산별 비용 확장 |
| fit.py | els/training.py | 내용 변경 | 371 | 571 | 307 | 학습·복구·조기중단. 상품·자산 수·기기·모델 저장 위치를 입력받음 |
| fit_qa.py | scripts/verify_training_source.py | 내용 변경 | 165 | 109 | 12 | 학습 기준 계산 대조. 세부 회귀검사는 tests에도 분리 |
| fitworker.py | — | 원본 전용 | 35 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| inputs/audit/test_contracts.py | — | 원본 전용 | 63 | 0 | 0 | 연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현 |
| inputs/audit/test_selection.py | — | 원본 전용 | 43 | 0 | 0 | 연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현 |
| inputs/build.py | els/config.py | 내용 변경 | 207 | 244 | 7 | 고정 발행 자료 변환을 사용자 계약·시장·거래 명세 입력으로 교체 |
| inputs/pricing.py | els/pricing.py | 내용 변경 | 143 | 95 | 12 | 발행 시 위험중립 할인 평가. 연구 당시 가격은 별도 보존 |
| joint_stage2.py | els/joint_stage2.py | 내용 변경 | 56 | 65 | 43 | 공동점수와 방향미분. 현물 거래비용을 자산별 입력으로 전환 |
| launch.py | — | 원본 전용 | 38 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| legacy.py | els/legacy.py | 내용 변경 | 121 | 30 | 21 | 학습망 초기화만 계승. 이전 구성항·KI 분리 부모는 배포 범위에서 제외 |
| metrics.py | els/metrics.py | 바이트 동일 | 99 | 99 | 99 | 헤징 오차·위험도·표본 비교와 저장 유틸리티 |
| models.py | els/models.py | 내용 변경 | 112 | 199 | 25 | 동결 앵커와 잔차 구간·시드 평균. 자산 수, 시점별 변동성, 한도를 입력화 |
| monitor.py | — | 원본 전용 | 199 | 0 | 0 | 실험용 GPU 관제 및 HTML 현황판 제외 |
| mse_stage2.py | els/mse_stage2.py | 내용 변경 | 106 | 115 | 93 | 탐색·보폭 축소·거래 방향을 유지하고 한도를 자산별로 검사 |
| newbank.py | els/newbank.py | 내용 변경 | 156 | 160 | 131 | 경로·구간 재사용. 차원, 자산별 수수료와 청산을 일반화 |
| pool_jobs.py | — | 원본 전용 | 170 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| prefetch.py | — | 원본 전용 | 93 | 0 | 0 | 연구 워커용 백그라운드 난수 선생성 제외. 날짜별 난수 자체는 stage2에서 생성 |
| resume_local.py | — | 원본 전용 | 36 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| seal.py | — | 원본 전용 | 69 | 0 | 0 | 분산 연구 산출물 봉인 제외. 이관 파일 지문은 별도 점검 |
| selection/contracts.py | — | 원본 전용 | 153 | 0 | 0 | 개별 연구 자료의 공시 파서 제외. 계약 입력은 config로 명시 |
| selection/market.py | els/calibration.py | 내용 변경 | 141 | 164 | 19 | 과거 호가 추출과 시장계수 추정. 신규 상품은 직접 입력도 가능 |
| selection/select8.py | — | 원본 전용 | 93 | 0 | 0 | 대표상품 사후 재선정 제외. 대표 8개 계약을 고정 |
| serve.py | — | 원본 전용 | 31 | 0 | 0 | 로컬 현황판 HTTP 실행기 제외 |
| stable48.py | els/stable48.py | 내용 변경 | 53 | 67 | 45 | 동결 부모와 내부 추론. 시드 수·자산 수·한도·기준일 검증 |
| stage2.py | els/stage2.py | 내용 변경 | 129 | 134 | 101 | 내부 대칭난수와 자동미분 기준 원장. 기존 3자산 난수 식별자 보존 |
| stageqa.py | scripts/check_actions.py | 내용 변경 | 127 | 137 | 12 | 연구 코드와 배포본의 조건부 주문·판정·민감도 직접 비교 |
| stageworker.py | scripts/reproduce.py | 내용 변경 | 251 | 260 | 19 | 원격 분산 워커에서 주문 재생·재계산·원장 비교를 분리 |
| study.py | els/reference.py | 내용 변경 | 161 | 124 | 8 | 대표상품 가중치·고정 난수·임계값·원장을 배포본 내부에서 확인 |
| worker.py | — | 원본 전용 | 155 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| — | els/__init__.py | 배포본 전용 | 0 | 1 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/__main__.py | 배포본 전용 | 0 | 120 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/experiment.py | 배포본 전용 | 0 | 158 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/journal.py | 배포본 전용 | 0 | 95 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/report.py | 배포본 전용 | 0 | 518 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/staged_results.py | 배포본 전용 | 0 | 85 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/stages.py | 배포본 전용 | 0 | 187 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/__init__.py | 배포본 전용 | 0 | 1 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/check_delivery.py | 배포본 전용 | 0 | 198 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/check_env.py | 배포본 전용 | 0 | 98 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/compare_block.py | 배포본 전용 | 0 | 74 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/compare_tail.py | 배포본 전용 | 0 | 83 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/export_contracts.py | 배포본 전용 | 0 | 48 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/issue_actions.py | 배포본 전용 | 0 | 58 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/new_product.py | 배포본 전용 | 0 | 122 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/pipeline.py | 배포본 전용 | 0 | 282 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/prices.py | 배포본 전용 | 0 | 22 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/rebuild_samples.py | 배포본 전용 | 0 | 145 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/reference_blocks.py | 배포본 전용 | 0 | 74 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/render_notes.py | 배포본 전용 | 0 | 151 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/run_notebooks.py | 배포본 전용 | 0 | 57 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/zero_crossing.py | 배포본 전용 | 0 | 171 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | tests/__init__.py | 배포본 전용 | 0 | 1 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_all.py | 배포본 전용 | 0 | 131 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_correction.py | 배포본 전용 | 0 | 181 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_hedging.py | 배포본 전용 | 0 | 258 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_market.py | 배포본 전용 | 0 | 178 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_market_sba.py | 배포본 전용 | 0 | 63 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_new_product.py | 배포본 전용 | 0 | 79 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_pipeline.py | 배포본 전용 | 0 | 198 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_reading.py | 배포본 전용 | 0 | 65 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_reference_resume.py | 배포본 전용 | 0 | 91 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_repeat_replay.py | 배포본 전용 | 0 | 102 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_report.py | 배포본 전용 | 0 | 162 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_samples.py | 배포본 전용 | 0 | 54 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_training.py | 배포본 전용 | 0 | 175 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_workflow.py | 배포본 전용 | 0 | 137 | 0 | 이관 모듈 회귀검사 |

## els8_repeat_20261227

| 원본 | 배포본 | 상태 | 원본 행 | 배포 행 | 일치 행 | 변경 범위 |
|---|---|---|---:|---:|---:|---|
| audit/build_pnl_histograms.py | — | 원본 전용 | 132 | 0 | 0 | 연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현 |
| audit/verify_repeat.py | — | 원본 전용 | 51 | 0 | 0 | 연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현 |
| bridge.py | — | 원본 전용 | 70 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| comparison.py | — | 원본 전용 | 128 | 0 | 0 | 기존·신규 반복 실험 간 전용 비교. 배포본은 기존 대표 8종 기준 |
| correction.py | els/correction.py | 내용 변경 | 197 | 223 | 163 | 동일한 Hard 가중 교정. 상품·상태·날짜·한도 검사와 자산 수 확장 |
| dual_policy.py | els/dual_policy.py | 내용 변경 | 92 | 102 | 80 | A 후보 중복 제거 및 B 독립 단측 검사. 지원하는 가중합 규칙을 명시 |
| engine.py | els/engine.py | 내용 변경 | 301 | 446 | 271 | 시장·계약·당일 체결 원장. 유효 관측일·전망·복수 요율·가변 차원 지원 |
| evaluation.py | els/hedging.py | 내용 변경 | 293 | 236 | 23 | 현금 원장과 주문 운용. 부모 임계값은 training, 재검증은 reproduce에도 분리 |
| fast.py | els/fast.py | 내용 변경 | 139 | 197 | 22 | 무거래구간 일괄 투영 및 비용 포함 손익. 자산·리자드 슬롯·자산별 비용 확장 |
| fit.py | els/training.py | 내용 변경 | 371 | 571 | 307 | 학습·복구·조기중단. 상품·자산 수·기기·모델 저장 위치를 입력받음 |
| fit_qa.py | scripts/verify_training_source.py | 내용 변경 | 165 | 109 | 12 | 학습 기준 계산 대조. 세부 회귀검사는 tests에도 분리 |
| fitworker.py | — | 원본 전용 | 39 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| inputs/audit/test_contracts.py | — | 원본 전용 | 63 | 0 | 0 | 연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현 |
| inputs/audit/test_selection.py | — | 원본 전용 | 43 | 0 | 0 | 연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현 |
| inputs/build.py | els/config.py | 내용 변경 | 207 | 244 | 7 | 고정 발행 자료 변환을 사용자 계약·시장·거래 명세 입력으로 교체 |
| inputs/pricing.py | els/pricing.py | 내용 변경 | 143 | 95 | 12 | 발행 시 위험중립 할인 평가. 연구 당시 가격은 별도 보존 |
| inputs/repeat.py | — | 원본 전용 | 156 | 0 | 0 | 후속 연구에서만 사용한 추가 경로·민감도 생성 제외 |
| joint_stage2.py | els/joint_stage2.py | 내용 변경 | 56 | 65 | 43 | 공동점수와 방향미분. 현물 거래비용을 자산별 입력으로 전환 |
| launch.py | — | 원본 전용 | 38 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| legacy.py | els/legacy.py | 내용 변경 | 121 | 30 | 21 | 학습망 초기화만 계승. 이전 구성항·KI 분리 부모는 배포 범위에서 제외 |
| metrics.py | els/metrics.py | 바이트 동일 | 99 | 99 | 99 | 헤징 오차·위험도·표본 비교와 저장 유틸리티 |
| models.py | els/models.py | 내용 변경 | 112 | 199 | 25 | 동결 앵커와 잔차 구간·시드 평균. 자산 수, 시점별 변동성, 한도를 입력화 |
| monitor.py | — | 원본 전용 | 217 | 0 | 0 | 실험용 GPU 관제 및 HTML 현황판 제외 |
| mse_stage2.py | els/mse_stage2.py | 내용 변경 | 106 | 115 | 93 | 탐색·보폭 축소·거래 방향을 유지하고 한도를 자산별로 검사 |
| newbank.py | els/newbank.py | 내용 변경 | 156 | 160 | 131 | 경로·구간 재사용. 차원, 자산별 수수료와 청산을 일반화 |
| pool_jobs.py | — | 원본 전용 | 180 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| prefetch.py | — | 원본 전용 | 93 | 0 | 0 | 연구 워커용 백그라운드 난수 선생성 제외. 날짜별 난수 자체는 stage2에서 생성 |
| resume_local.py | — | 원본 전용 | 36 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| seal.py | — | 원본 전용 | 139 | 0 | 0 | 분산 연구 산출물 봉인 제외. 이관 파일 지문은 별도 점검 |
| serve.py | — | 원본 전용 | 32 | 0 | 0 | 로컬 현황판 HTTP 실행기 제외 |
| stable48.py | els/stable48.py | 내용 변경 | 53 | 67 | 45 | 동결 부모와 내부 추론. 시드 수·자산 수·한도·기준일 검증 |
| stage2.py | els/stage2.py | 내용 변경 | 129 | 134 | 101 | 내부 대칭난수와 자동미분 기준 원장. 기존 3자산 난수 식별자 보존 |
| stageqa.py | scripts/check_actions.py | 내용 변경 | 127 | 137 | 12 | 연구 코드와 배포본의 조건부 주문·판정·민감도 직접 비교 |
| stageworker.py | scripts/reproduce.py | 내용 변경 | 251 | 260 | 19 | 원격 분산 워커에서 주문 재생·재계산·원장 비교를 분리 |
| study.py | els/reference.py | 내용 변경 | 173 | 124 | 8 | 대표상품 가중치·고정 난수·임계값·원장을 배포본 내부에서 확인 |
| worker.py | — | 원본 전용 | 155 | 0 | 0 | 연구실 전용 서버 연결·분산 배정·프로세스 실행 제외 |
| — | els/__init__.py | 배포본 전용 | 0 | 1 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/__main__.py | 배포본 전용 | 0 | 120 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/calibration.py | 배포본 전용 | 0 | 164 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/experiment.py | 배포본 전용 | 0 | 158 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/journal.py | 배포본 전용 | 0 | 95 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/report.py | 배포본 전용 | 0 | 518 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/staged_results.py | 배포본 전용 | 0 | 85 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | els/stages.py | 배포본 전용 | 0 | 187 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/__init__.py | 배포본 전용 | 0 | 1 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/check_delivery.py | 배포본 전용 | 0 | 198 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/check_env.py | 배포본 전용 | 0 | 98 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/compare_block.py | 배포본 전용 | 0 | 74 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/compare_sources.py | 배포본 전용 | 0 | 282 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/compare_tail.py | 배포본 전용 | 0 | 83 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/export_contracts.py | 배포본 전용 | 0 | 48 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/issue_actions.py | 배포본 전용 | 0 | 58 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/new_product.py | 배포본 전용 | 0 | 122 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/pipeline.py | 배포본 전용 | 0 | 282 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/prices.py | 배포본 전용 | 0 | 22 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/rebuild_samples.py | 배포본 전용 | 0 | 145 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/reference_blocks.py | 배포본 전용 | 0 | 74 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/render_notes.py | 배포본 전용 | 0 | 151 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/run_notebooks.py | 배포본 전용 | 0 | 57 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | scripts/zero_crossing.py | 배포본 전용 | 0 | 171 | 0 | 이관 패키지에 추가한 모듈·교육용 실행 도구 |
| — | tests/__init__.py | 배포본 전용 | 0 | 1 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_all.py | 배포본 전용 | 0 | 131 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_correction.py | 배포본 전용 | 0 | 181 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_hedging.py | 배포본 전용 | 0 | 258 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_market.py | 배포본 전용 | 0 | 178 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_market_sba.py | 배포본 전용 | 0 | 63 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_new_product.py | 배포본 전용 | 0 | 79 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_pipeline.py | 배포본 전용 | 0 | 198 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_reading.py | 배포본 전용 | 0 | 65 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_reference_resume.py | 배포본 전용 | 0 | 91 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_repeat_replay.py | 배포본 전용 | 0 | 102 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_report.py | 배포본 전용 | 0 | 162 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_samples.py | 배포본 전용 | 0 | 54 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_training.py | 배포본 전용 | 0 | 175 | 0 | 이관 모듈 회귀검사 |
| — | tests/test_workflow.py | 배포본 전용 | 0 | 137 | 0 | 이관 모듈 회귀검사 |
