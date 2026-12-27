# 기술이전 환경 설치와 첫 실습

## 1. 설치 범위 선택

한양대 팀의 [seed-ensemble-261215 기준 커밋](https://github.com/JUHWANKIM-ai/PI-DeepONet-ELS/tree/564edf042384b164480bfe37f296ee6f0e11f084)은 `564edf042384b164480bfe37f296ee6f0e11f084`입니다. 배포본의 [requirements.txt](../requirements.txt)는 그 팀이 명시한 13개 직접 의존성을 담습니다. **64비트 Python 3.11과 PyTorch 2.9.1+cu128**을 씁니다. PyTorch 패키지의 CUDA 빌드를 지정하려고 [PyTorch 공식 설치 목록의 12.8용 저장소](https://pytorch.org/get-started/previous-versions/)를 사용합니다.

기존 연구 환경을 그대로 두고 **새 환경 하나만** 만듭니다. 이 문서의 모든 명령은 `requirements.txt`가 보이는 배포본 최상위 폴더에서 실행하세요.

| 사용 목적 | 선택할 방법 |
|---|---|
| 설치 없이 대표상품 결과 먼저 확인 | [대표상품 성과표](../results/reference/index.html)를 브라우저에서 열기 |
| Windows에서 검증에 사용한 세부 버전까지 재현 | 2절의 venv와 `-TestedWindowsLock` |
| Windows에서 한양대 직접 의존성과 CUDA 빌드 통일 | 2절의 기본 venv |
| Linux x86-64에서 별도 가상환경 구성 | 3절 |
| Windows 또는 Linux에서 conda로 관리 | 4절 |
| 이미 환경이 있는 경우 | 설치를 건너뛰고 5절의 읽기 전용 검사 |

[requirements-tested.txt](../requirements-tested.txt)는 **이 배포본의 Windows 검증 환경**에서 기록한 패키지 74개의 버전입니다. `pywin32` 등 운영체제별 항목을 포함합니다. 한양대가 공개한 목록과 Windows 검증용 목록은 범위가 다릅니다. Linux에서는 13개 버전과 CUDA 빌드를 맞추고 운영체제별 하위 의존성은 해당 플랫폼의 설치 도구가 해결합니다.

## 2. Windows PowerShell에서 venv 사용

Python 3.11 64비트와 Python Launcher가 설치되어 있는지 확인합니다.

```powershell
py -3.11 --version
```

검증한 Windows 패키지 74개까지 동일하게 맞추려면 아래 한 줄을 실행하세요.

```powershell
.\install.ps1 -TestedWindowsLock
```

직접 의존성 13개와 CUDA 빌드만 맞추려면 위 명령 대신 `.\install.ps1`을 실행합니다. 기존 `.venv`가 있으면 설치기가 해당 폴더를 보호하기 위해 중지합니다. 다른 위치의 Python과 새 설치 경로를 사용하려면 다음과 같이 지정합니다.

```powershell
.\install.ps1 -Python 'C:\Tools\Python311\python.exe' -VenvPath 'D:\venvs\skku-els311'
```

설치기는 가상환경을 만든 다음 해당 환경 안의 실행 파일만 호출합니다. 마지막에 `pip check`와 버전 검사를 수행합니다. 기본 경로라면 다음 두 방법 중 하나로 새 Python을 사용합니다.

```powershell
# 활성화하지 않고 전용 Python으로 직접 실행
.\.venv\Scripts\python.exe -B scripts\check_env.py

# 또는 현재 PowerShell 창에서만 활성화
.\.venv\Scripts\Activate.ps1
```

회사 정책으로 PowerShell 스크립트 실행이 제한되면 정책을 바꾸지 않고 아래 명령들을 한 줄씩 실행해도 됩니다. 비어 있는 새 경로를 사용하세요.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.9.1+cu128" --index-url https://download.pytorch.org/whl/cu128 --no-deps
.\.venv\Scripts\python.exe -m pip install -r requirements-tested.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B scripts\check_env.py --require-lock
```

여기서 `--no-deps`는 다음 줄에서 잠금 목록 전체를 설치하기 때문에 붙입니다. 일반 설치에서는 `--no-deps`를 빼고 두 번째 설치 대상을 `requirements.txt`로 바꾸세요. 이후 예제의 `python`은 활성화된 환경의 Python입니다. 활성화하지 않았다면 해당 자리에 `.\.venv\Scripts\python.exe`를 사용합니다.

## 3. Linux에서 venv 사용

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.9.1+cu128" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -B scripts/check_env.py
```

터미널을 다시 열면 배포 폴더에서 `source .venv/bin/activate`만 다시 실행합니다.

## 4. conda 사용

[environment.yml](../environment.yml)이 있는 폴더에서 [conda env create](https://docs.conda.io/projects/conda/en/latest/commands/env/create.html)를 실행합니다. 기존 가격팀 환경과 분리하기 위해 기본 이름은 `skku-els311`로 지정했습니다. 같은 이름이 있으면 `--name` 뒤에 다른 이름을 정하고 활성화할 때도 같은 이름을 입력하세요.

```bash
conda env create --file environment.yml --name skku-els311
conda activate skku-els311
python -m pip check
python -B scripts/check_env.py
```

Windows에서는 첫 줄을 `.\install.ps1 -Environment conda -CondaName skku-els311`로 대체할 수 있습니다. `environment.yml`이 같은 폴더의 `requirements.txt`를 참조하므로 파일을 따로 옮기지 마세요.

## 5. 환경이 맞는지 확인

```bash
python -B scripts/check_env.py
```

출력 첫 항목이 `"ok": true`이면 64비트 Python 3.11, 직접 의존성 13개, PyTorch CUDA 12.8 빌드, CPU 텐서 연산을 확인한 것입니다. 검사기는 패키지를 설치하거나 파일을 수정하지 않습니다. 실패하면 종료 코드 1을 반환합니다.

| 출력 | 읽는 방법 |
|---|---|
| `source_pins_equal` | 배포본의 직접 의존성이 기준 커밋의 버전 목록과 일치하는지 확인 |
| `packages` | 각 패키지의 요구 버전과 설치 버전 비교 |
| `runtime.cuda_build` | 설치된 PyTorch가 포함하는 CUDA 빌드. 이 환경은 12.8 |
| `runtime.cuda_available` | 기본 검사는 GPU를 조회하지 않아 `null`로 표시 |
| `windows_lock.matches` | Windows에서 잠금 목록 74개를 추가 비교. 다른 플랫폼은 `null` |

Windows에서 74개 버전까지 검사 통과 조건으로 지정하려면 `python -B scripts/check_env.py --require-lock`을 실행하세요. 실제 GPU를 사용할 환경에서만 `python -B scripts/check_env.py --require-cuda`를 추가로 실행하세요. 이 옵션은 PyTorch가 CUDA 장치를 인식하는지 확인합니다. GPU의 처리 속도와 메모리 여유는 별도 측정이 필요합니다.

검증 기록은 [environment.json](../validation/environment.json)에 있습니다. **Windows 검증 환경에서 이미 설치된 패키지와 CPU 연산을 확인**했습니다. Windows 설치기와 conda 설정은 구문을 검사했습니다. 새 환경 설치 전 과정과 Linux 설치는 기술이전 대상 장비에서 별도로 확인합니다.

## 6. VS Code에서 실습 노트북 열기

1. 새 환경에서 `python -m ipykernel install --user --name skku-els311 --display-name "SKKU ELS (Python 3.11)"`을 실행합니다. [IPython 커널 등록 안내](https://ipython.readthedocs.io/en/stable/install/kernel_install.html)에 따라 현재 환경 경로가 사용자 계정의 Jupyter 커널 목록에 등록됩니다. 같은 이름의 커널이 이미 있으면 고유한 다른 이름으로 등록하세요.
2. VS Code에서 Microsoft의 **Python** 및 **Jupyter** 확장을 준비합니다. **파일 → 폴더 열기**로 `SKKU-ELS-Hedging` 전체를 열고 [notebooks 폴더](../notebooks)의 첫 실습 파일을 선택합니다.
3. 오른쪽 위 **Select Kernel**에서 **SKKU ELS (Python 3.11)**을 선택합니다. 터미널과 노트북은 서로 다른 인터프리터를 사용할 수 있습니다. [VS Code의 노트북 사용 안내](https://code.visualstudio.com/docs/datascience/jupyter-notebooks)를 참고하세요.
4. 셀을 위에서부터 실행합니다. 먼저 아래처럼 Python과 PyTorch 버전을 확인한 후, 제공된 짧은 실습과 저장된 사례 검증을 진행하세요.

```python
import sys
import torch

print(sys.version_info[:2])  # (3, 11)
print(torch.__version__)    # 2.9.1+cu128
print(torch.version.cuda)   # 12.8
```

## 7. 계산과 결과표 확인

```bash
python -B -m unittest discover -s tests -p "test_training.py" -v
python -B -m unittest discover -s tests -p "test_report.py" -v
python -B -m els.report --output results/first_demo
```

첫 검사는 짧은 CPU 학습, 중단 후 재개, 기울기와 거래비용 계산을 점검합니다. 두 번째는 원장 정합성과 성과표 수치를 확인합니다. 마지막 명령은 저장된 연구 원장을 읽어 `results/first_demo/index.html`과 `summary.csv`를 생성합니다. 이 단계에서는 새 장기 학습이나 Weighted BGDH 전체 재평가를 시작하지 않습니다.
