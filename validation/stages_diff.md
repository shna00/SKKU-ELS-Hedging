# 실행 단계 분리 전후의 Python 코드 대조

기준 커밋 `4be7d2f0ecf28c9fa18f90ca6f1435d2370417d2`의 모든 Python 파일과 이번 배포본을 같은 경로끼리 대조했습니다. 빈 파일, 빈 줄, 주석, 들여쓰기, BOM, 개행을 포함하며 새로 추가하거나 삭제한 파일도 집계했습니다. 가상환경, 노트북, 문서와 결과 데이터는 Python 소스 집계에서 제외했습니다.

| 구분 | 파일 | 전체 행 | 바이트 일치 행 | 나머지 행 | 미확인 행 |
|---|---:|---:|---:|---:|---:|
| 분리 전 | 51 | 7,448 | 7,404 | 44 | 0 |
| 분리 후 | 59 | 8,682 | 7,404 | 1,278 | 0 |

동일한 파일 48개, 변경 3개, 추가 8개, 삭제 0개입니다. [파일별 SHA-256과 137개 대조 구간](stages_diff.json)에서 두 버전의 첫 행부터 마지막 행까지 누락과 중복을 검사했습니다. 구간 번호는 0부터 시작하며 끝 번호는 포함하지 않습니다.

## 변경 내역

| 파일 | 구분 | 이전 행 | 현재 행 | 일치 행 |
|---|---|---:|---:|---:|
| [els/experiment.py](../els/experiment.py) | 변경 | 116 | 158 | 104 |
| [els/journal.py](../els/journal.py) | 추가 | 0 | 95 | 0 |
| [els/report.py](../els/report.py) | 변경 | 494 | 518 | 476 |
| [els/staged_results.py](../els/staged_results.py) | 추가 | 0 | 85 | 0 |
| [els/stages.py](../els/stages.py) | 추가 | 0 | 187 | 0 |
| [scripts/pipeline.py](../scripts/pipeline.py) | 추가 | 0 | 282 | 0 |
| [scripts/reference_blocks.py](../scripts/reference_blocks.py) | 추가 | 0 | 74 | 0 |
| [scripts/reproduce.py](../scripts/reproduce.py) | 변경 | 235 | 260 | 221 |
| [tests/test_all.py](../tests/test_all.py) | 추가 | 0 | 131 | 0 |
| [tests/test_pipeline.py](../tests/test_pipeline.py) | 추가 | 0 | 198 | 0 |
| [tests/test_reference_resume.py](../tests/test_reference_resume.py) | 추가 | 0 | 91 | 0 |

행 대조는 코드 변경 범위를 확인합니다. 학습과 평가의 수치 일치 여부는 별도의 회귀시험과 [원장 재현 절차](../docs/REPRODUCTION.md)로 확인합니다. [연구용 원본 두 개와 배포본의 대조](comparison.md)도 함께 제공합니다.
