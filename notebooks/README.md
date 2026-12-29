# ELS 헤징 실습 노트

**오프라인 실습**　[최신 ZIP](https://github.com/shna00/SKKU-ELS-Hedging/archive/refs/heads/main.zip)을 모두 풀고 `START_HERE.html`을 브라우저에서 여세요. **실습 노트 12개 보기**를 누르면 흰 배경에 설명, 코드, 표와 그림이 함께 열립니다. 코드를 실행하려면 Jupyter 또는 VS Code에서 `notebooks` 폴더의 `.ipynb` 파일을 여세요.

GitHub에서 아래 링크를 선택하면 노트북 미리보기가 열립니다. ZIP의 흰색 읽기 화면은 인터넷 연결 없이도 열립니다. GitHub, Jupyter, VS Code에서 원본을 열면 해당 서비스의 테마 설정을 따릅니다.

- [00 · 환경과 모형 확인](00_environment_setup.ipynb)
- [01 · 계약 조건과 지급](01_contract.ipynb)
- [02 · 금리·상관·배당](02_market.ipynb)
- [03 · 미래 전망 구분](03_forecast.ipynb)
- [04 · 초기 프리미엄](04_premium.ipynb)
- [05 · 헤지 계정 결산](05_funded_account.ipynb)
- [06 · 최소분산 앵커](06_anchor.ipynb)
- [07 · 잔차망 학습과 복원](07_residual_training.ipynb)
- [08 · 5시드 앙상블](08_ensemble.ipynb)
- [09 · Weighted BGDH](09_weighted_bgdh.ipynb)
- [10 · 일별 주문과 상환](10_daily_hedge.ipynb)
- [11 · 성과 해석](11_performance_evaluation.ipynb)

## 실습 자료 갱신

[환경 설치](../docs/INSTALL.md)를 마친 뒤 프로젝트 최상위 폴더에서 실행합니다.

- `python -B scripts/render_notes.py`는 저장된 셀과 출력으로 읽기용 HTML을 만듭니다. 실습에서 코드를 수정했다면 셀을 실행하고 저장한 뒤 이 명령을 사용하세요.
- `python -B -m els.report`는 등록된 8개 상품의 원장으로 [성과표와 그림](../results/reference/README.md)을 만듭니다. 학습이나 교정을 다시 할 필요가 없습니다.

원본 파일을 수정하면 배포 시의 검사 지문과 달라집니다. 실습용 사본에서 작업하세요.
