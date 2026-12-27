"""기술이전 환경을 읽기 전용으로 검사한다. 출력은 표준 출력의 JSON 한 건이다.

    python -B scripts/check_env.py
    python -B scripts/check_env.py --require-lock
    python -B scripts/check_env.py --require-cuda

기본 검사에는 GPU 접근이나 설치가 필요 없다. 경로·사용자·장치 식별자는 기록하지 않는다.
"""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "564edf042384b164480bfe37f296ee6f0e11f084"
CUDA_BUILD = "2.9.1+cu128"
# 줄바꿈에 관계없이 원본의 실제 최상위 패키지 제약을 비교한다.
EXPECTED = {
    "numpy": "2.3.0", "pandas": "2.3.0", "scipy": "1.16.0", "scikit-learn": "1.7.1",
    "pyarrow": "20.0.0", "pyyaml": "6.0.2", "torch": "2.9.1", "lightgbm": "4.6.0",
    "xgboost": "3.2.0", "matplotlib": "3.9.2", "ipykernel": "6.29.5",
    "nbconvert": "7.17.1", "jupyter-core": "5.8.1",
}


def _read(file):
    pins = {}
    for i, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines(), start=1):
        spec = line.partition("#")[0].strip()
        if not spec:
            continue
        m = re.fullmatch(r"([a-zA-Z0-9._-]+)==([a-zA-Z0-9.+_-]+)", spec)
        if not m:
            raise ValueError(f"Invalid pin in {file.name}, line {i}")
        name = re.sub("[-_.]+", "-", m[1]).lower()
        if name in pins:
            raise ValueError(f"Duplicate pin in {file.name}, line {i}")
        pins[name] = m[2]
    return pins


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check(require_lock=False, require_cuda=False):
    """13개 직접 의존성은 모든 OS에서 검사하고, Windows 잠금 목록은 선택적으로 강제한다."""
    req = ROOT / "requirements.txt"
    pins = _read(req)
    actual = {k: _version(k) for k in EXPECTED}
    expected = dict(EXPECTED, torch=CUDA_BUILD)
    versions = {k: {"expected": v, "installed": actual[k], "ok": actual[k] == v}
                for k, v in expected.items()}
    py_ok = sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32
    is_win = sys.platform == "win32"
    lock = _read(ROOT / "requirements-tested.txt")
    differing = [k for k, v in lock.items() if _version(k) != v] if is_win else None
    lock_ok = is_win and not differing
    runtime = {"torch": None, "cuda_build": None, "cuda_available": None, "tensor_cpu": False}
    try:
        # 기본 검사는 장치 조회 없이 CPU에서 텐서 하나만 계산한다.
        import torch
        runtime["torch"] = str(torch.__version__)
        runtime["cuda_build"] = torch.version.cuda
        runtime["tensor_cpu"] = torch.tensor([1., 2.], device="cpu").sum().item() == 3.
        if require_cuda:
            runtime["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        runtime["import_error"] = type(exc).__name__
    ok = (py_ok and pins == EXPECTED and all(row["ok"] for row in versions.values())
          and runtime["torch"] == CUDA_BUILD and runtime["cuda_build"] == "12.8"
          and runtime["tensor_cpu"] and (not require_lock or lock_ok)
          and (not require_cuda or runtime["cuda_available"] is True))
    return {
        "ok": ok, "hanyang_commit": COMMIT, "python": platform.python_version(),
        "python_311_64bit": py_ok, "os": platform.system(),
        "requirements_sha256": hashlib.sha256(req.read_bytes()).hexdigest(),
        "source_pins_equal": pins == EXPECTED, "packages": versions, "runtime": runtime,
        "windows_lock": {"required": require_lock, "checked": is_win, "count": len(lock),
                         "matches": lock_ok if is_win else None, "mismatched": differing},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-lock", action="store_true", help="Windows 잠금 목록 전체도 일치해야 통과")
    parser.add_argument("--require-cuda", action="store_true", help="GPU 드라이버와 CUDA 장치 접근도 확인")
    opts = parser.parse_args()
    record = check(opts.require_lock, opts.require_cuda)
    print(json.dumps(record, ensure_ascii=True, indent=2))
    raise SystemExit(0 if record["ok"] else 1)
