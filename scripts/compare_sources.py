"""연구본 두 개와 배포본의 모든 .py 파일 및 물리 행을 대조합니다.

연구실에서 기본 실행하면 두 원본 폴더는 읽기만 합니다. 원본 소스가 포함되는
줄별 차이는 배포 루트 밖의 비공개 검토 폴더에만 씁니다. 기술이전 수령자는
원본이 없어도 --verify로 포함된 배포본의 소스 지문과 구간 전수성을 재검사할 수 있습니다.
"""
import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import difflib
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "validation"
PRIVATE = ROOT.parent / "els_delivery_build" / "private_review"
BASELINES = ("els8_ensemble_20261224", "els8_repeat_20261227")
EXCLUDE = {".git", ".venv", "venv", "__pycache__", ".pytest_cache",
           ".ipynb_checkpoints", "build", "dist"}

# 모듈이 분리되거나 통합된 경우 가장 가까운 주 기능을 한 곳에 대응시킵니다.
# 같은 줄을 두 번 세지 않도록 파일 대응은 비교군별 일대일입니다.
RELOCATED = {
    "evaluation.py": ("els/hedging.py", "현금 원장과 주문 운용. 부모 임계값은 training, 재검증은 reproduce에도 분리"),
    "fit.py": ("els/training.py", "학습·복구·조기중단. 상품·자산 수·기기·모델 저장 위치를 입력받음"),
    "fit_qa.py": ("scripts/verify_training_source.py", "학습 기준 계산 대조. 세부 회귀검사는 tests에도 분리"),
    "inputs/build.py": ("els/config.py", "고정 발행 자료 변환을 사용자 계약·시장·거래 명세 입력으로 교체"),
    "inputs/pricing.py": ("els/pricing.py", "발행 시 위험중립 할인 평가. 연구 당시 가격은 별도 보존"),
    "selection/market.py": ("els/calibration.py", "과거 호가 추출과 시장계수 추정. 신규 상품은 직접 입력도 가능"),
    "stageqa.py": ("scripts/check_actions.py", "연구 코드와 배포본의 조건부 주문·판정·민감도 직접 비교"),
    "stageworker.py": ("scripts/reproduce.py", "원격 분산 워커에서 주문 재생·재계산·원장 비교를 분리"),
    "study.py": ("els/reference.py", "대표상품 가중치·고정 난수·임계값·원장을 배포본 내부에서 확인"),
    "audit/coverage.py": ("scripts/compare_sources.py", "두 연구본과 배포본의 행 구간 및 파일 지문을 기록"),
}
CORE = {
    "correction.py": "동일한 Hard 가중 교정. 상품·상태·날짜·한도 검사와 자산 수 확장",
    "dual_policy.py": "A 후보 중복 제거 및 B 독립 단측 검사. 지원하는 가중합 규칙을 명시",
    "engine.py": "시장·계약·당일 체결 원장. 유효 관측일·전망·복수 요율·가변 차원 지원",
    "fast.py": "무거래구간 일괄 투영 및 비용 포함 손익. 자산·리자드 슬롯·자산별 비용 확장",
    "joint_stage2.py": "공동점수와 방향미분. 현물 거래비용을 자산별 입력으로 전환",
    "legacy.py": "학습망 초기화만 계승. 이전 구성항·KI 분리 부모는 배포 범위에서 제외",
    "metrics.py": "헤징 오차·위험도·표본 비교와 저장 유틸리티",
    "models.py": "동결 앵커와 잔차 구간·시드 평균. 자산 수, 시점별 변동성, 한도를 입력화",
    "mse_stage2.py": "탐색·보폭 축소·거래 방향을 유지하고 한도를 자산별로 검사",
    "newbank.py": "경로·구간 재사용. 차원, 자산별 수수료와 청산을 일반화",
    "stable48.py": "동결 부모와 내부 추론. 시드 수·자산 수·한도·기준일 검증",
    "stage2.py": "내부 대칭난수와 자동미분 기준 원장. 기존 3자산 난수 식별자 보존",
}
OMITTED = {
    "prefetch.py": "연구 워커용 백그라운드 난수 선생성 제외. 날짜별 난수 자체는 stage2에서 생성",
    "comparison.py": "기존·신규 반복 실험 간 전용 비교. 배포본은 기존 대표 8종 기준",
    "seal.py": "분산 연구 산출물 봉인 제외. 이관 파일 지문은 별도 점검",
    "monitor.py": "실험용 GPU 관제 및 HTML 현황판 제외",
    "serve.py": "로컬 현황판 HTTP 실행기 제외",
    "selection/contracts.py": "개별 연구 자료의 공시 파서 제외. 계약 입력은 config로 명시",
    "selection/select8.py": "대표상품 사후 재선정 제외. 대표 8개 계약을 고정",
    "inputs/repeat.py": "후속 연구에서만 사용한 추가 경로·민감도 생성 제외",
}
LABELS = {"same": "바이트 동일", "layout": "BOM·개행", "changed": "내용 변경",
          "source_only": "원본 전용", "delivery_only": "배포본 전용"}


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(blob):
    return sha256(blob).hexdigest()


@dataclass
class File:
    name: str
    raw: list
    text: list

    @classmethod
    def read(cls, root, path):
        # bytes.splitlines는 LF, CRLF, CR만 끊습니다. 한글 주석의 다른 문자로
        # 코드 한 줄이 여러 줄로 쪼개지는 일을 피하고 마지막 개행도 보존합니다.
        name = path.relative_to(root).as_posix()
        data = path.read_bytes()
        raw = data.splitlines(keepends=True)
        check(b"".join(raw) == data, name)
        text = [line.rstrip(b"\r\n").decode("utf-8-sig" if i == 0 else "utf-8")
                for i, line in enumerate(raw)]
        ast.parse(data.decode("utf-8-sig"), filename=name)
        return cls(name, raw, text)

    def meta(self):
        return dict(name=self.name, lines=len(self.raw), sha256=digest(b"".join(self.raw)))


def files(root):
    check(root.is_dir(), f"{root.name} 폴더가 없습니다. 수령본 점검은 --verify를 사용하세요.")
    items = {}
    for p in sorted(root.rglob("*.py")):
        if EXCLUDE.intersection(p.relative_to(root).parts[:-1]):
            continue
        check(p.resolve().is_relative_to(root.resolve()), p.name)
        item = File.read(root, p)
        items[item.name] = item
    check(items, f"{root.name}에 파이썬 소스가 없습니다.")
    return items


def pairs(old, current):
    unused = set(current)
    for name in old:
        if name in RELOCATED:
            dest, note = RELOCATED[name]
        elif name in CORE:
            dest, note = "els/" + name, CORE[name]
        else:
            dest = None
            default = ("연구 환경 전용 QA·데이터 점검. 이관 검사는 별도 구현"
                       if "audit/" in name else "연구실 전용 서버 연결·분산 배정·프로세스 실행 제외")
            note = OMITTED.get(name, default)
        if dest:
            check(dest in unused, f"대응 파일 중복 또는 누락 {dest}")
            unused.remove(dest)
        yield old[name], current.get(dest), note
    for name in sorted(unused):
        note = "이관 패키지에 추가한 모듈·교육용 실행 도구"
        if name.startswith("tests/"):
            note = "이관 모듈 회귀검사"
        yield None, current[name], note


def inspect(old, new, note, stream):
    a = old or File("/dev/null", [], [])
    b = new or File("/dev/null", [], [])
    left, right = a.meta(), b.meta()
    status = ("delivery_only" if old is None else "source_only" if new is None else
              "same" if left["sha256"] == right["sha256"] else
              "layout" if a.text == b.text else "changed")
    # 공백, 들여쓰기와 주석은 그대로 비교합니다. BOM과 줄끝 형식은 본문 정렬에서만
    # 제외하고 원본 바이트 지문에는 포함합니다. 짧은 반복행도 빠짐없이 정렬합니다.
    ops = difflib.SequenceMatcher(None, a.text, b.text, autojunk=False).get_opcodes()
    spans = []
    stream.write(f"\n--- {a.name}\n+++ {b.name}\n")
    for op, i, j, k, l in ops:
        left_sha = digest(b"".join(a.raw[i:j]))
        right_sha = digest(b"".join(b.raw[k:l]))
        if op == "equal":
            check(a.text[i:j] == b.text[k:l], "일치 구간 오류")
        spans.append([op, i, j, k, l, left_sha, right_sha])
        stream.write(f"@@ {op} old[{i}:{j}] new[{k}:{l}] @@\n")
        if op == "equal":
            stream.writelines(" " + x + "\n" for x in a.text[i:j])
        else:
            stream.writelines("-" + x + "\n" for x in a.text[i:j])
            stream.writelines("+" + x + "\n" for x in b.text[k:l])
    return dict(source=left if old else None, delivery=right if new else None,
                status=status, role=note, spans=spans)


def verify(rows, old, current):
    # 빈 파일과 삽입·삭제도 포함하여 양쪽에서 파일마다 단 한 번, 첫 행부터
    # 마지막 행까지 누락과 중복 없이 방문했는지 재검사합니다.
    seen = [set(), set()]
    totals = Counter()
    for row in rows:
        keys = ("source", "delivery")
        objects = [None, None]
        expected = [0, 0]
        for side, folder in enumerate((old, current)):
            meta = row[keys[side]]
            if meta is None:
                continue
            name = meta["name"]
            expected[side] = meta["lines"]
            check(name not in seen[side], "중복 파일 " + name)
            seen[side].add(name)
            if folder is not None:
                check(name in folder and folder[name].meta() == meta, "파일 변경 또는 누락 " + name)
                objects[side] = folder[name]
        cursor = [0, 0]
        for op, i, j, k, l, h, g in row["spans"]:
            check(cursor == [i, k] and i <= j and k <= l, "행 누락 또는 중복")
            check((op == "equal" and j-i == l-k > 0)
                  or (op == "insert" and j == i and k < l)
                  or (op == "delete" and i < j and k == l)
                  or (op == "replace" and i < j and k < l), "행 구간 형식 오류")
            for obj, start, end, value in ((objects[0], i, j, h), (objects[1], k, l, g)):
                if obj is not None:
                    check(digest(b"".join(obj.raw[start:end])) == value,
                          f"구간 지문 오류 {obj.name} [{start}:{end}]")
            cursor = [j, l]
            totals["spans"] += 1
            if op == "equal":
                totals["matching_text"] += j-i
        check(cursor == expected, "파일 끝에 미확인 행이 있습니다.")
        totals["source_lines"] += expected[0]
        totals["delivery_lines"] += expected[1]
        totals[row["status"]] += 1
    if old is not None:
        check(seen[0] == set(old), "원본 파일 누락")
    check(seen[1] == set(current), "배포본 파일 누락")
    totals.update(source_files=len(seen[0]), delivery_files=len(seen[1]))
    return dict(totals)


def markdown(report):
    out = [
        "# 연구 코드와 기술이전 코드의 전수 대조",
        "",
        "두 연구본의 모든 Python 파일을 각각 같은 배포본과 비교했습니다. "
        "하위 입력·선정·검사·서버 운영 코드, 빈 파일, 새 실습 도구와 테스트를 포함합니다. "
        "가상환경·빌드 폴더, 데이터·모델, 노트북 및 문서는 Python 파일 집계에서 제외합니다.",
        "",
        "한 파일을 여러 번 세지 않도록 분할·통합된 모듈은 가장 가까운 기능을 기준으로 "
        "일대일 배치했습니다. 원본 전용은 해당 파일 자체를 이관하지 않았다는 뜻입니다. "
        "동일한 기능이 여러 모듈로 나뉜 경우에는 비고를 함께 확인하세요.",
        "",
        "파일 및 구간 지문은 BOM과 개행을 포함한 원시 바이트의 SHA-256입니다. 본문 일치 행은 "
        "선두 BOM 및 개행 형식만 제외해 정렬하고 빈 줄·주석·공백을 보존했습니다. "
        "모든 구간은 첫 줄부터 마지막 줄까지 한 번씩 이어지는지 검사했습니다.",
        "",
        "**해석 범위**  행 전수 대조로 확인하는 내용은 파일·행 누락과 변경 위치입니다. "
        "수치적 동등성과 전략의 성능은 별도 회귀시험 및 경로 재현 보고서로 확인해야 합니다. "
        "두 비교의 배포본은 동일하므로 줄 수를 더하지 않습니다.",
        "",
        "| 연구본 | 원본 파일 / 행 | 배포 파일 / 행 | 일치 본문 행 | 비교 구간 | 양쪽 누락 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, info in report["baselines"].items():
        t = info["counts"]
        out.append(f"| {name} | {t['source_files']:,} / {t['source_lines']:,} "
                   f"| {t['delivery_files']:,} / {t['delivery_lines']:,} "
                   f"| {t['matching_text']:,} | {t['spans']:,} | 0 |")
    out += ["", "배포본에서 `python -B scripts/compare_sources.py --verify`로 배포 소스의 "
            "파일·구간 지문과 양쪽 행 번호를 다시 검사할 수 있습니다. "
            "[구간별 원본·배포본 지문](comparison.json)은 각 행 범위를 0부터 시작하고 "
            "끝 번호를 제외하는 파이썬 슬라이스로 표시합니다. 원본 연구 코드는 포함하지 않았습니다."]
    for name, info in report["baselines"].items():
        out += ["", "## " + name, "",
                "| 원본 | 배포본 | 상태 | 원본 행 | 배포 행 | 일치 행 | 변경 범위 |",
                "|---|---|---|---:|---:|---:|---|"]
        for row in info["files"]:
            a, b = row["source"] or {}, row["delivery"] or {}
            equal = sum(j-i for op, i, j, *_ in row["spans"] if op == "equal")
            out.append(f"| {a.get('name', '—')} | {b.get('name', '—')} | {LABELS[row['status']]} "
                       f"| {a.get('lines',0)} | {b.get('lines',0)} | {equal} | {row['role']} |")
    return "\n".join(out) + "\n"


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify", action="store_true", help="원본 폴더 없이 배포본의 파일·구간 지문 재검사")
    verify_only = args.parse_args().verify
    current = files(ROOT)
    path = REPORT / "comparison.json"
    if verify_only:
        report = json.loads(path.read_text(encoding="utf-8"))
        check(set(report["baselines"]) == set(BASELINES), "비교군 누락")
        for name, info in report["baselines"].items():
            check(info["counts"] == verify(info["files"], None, current), "요약 불일치")
            print(name, "delivery hashes and span coverage OK")
        return
    check(not PRIVATE.resolve().is_relative_to(ROOT.resolve()), "배포본 내부에 원본 차이를 저장할 수 없습니다.")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    report = {"span_schema": ["op", "source_start", "source_end", "delivery_start", "delivery_end",
                              "source_sha256", "delivery_sha256"],
              "indexing": "0-based, end exclusive", "baselines": {}}
    for name in BASELINES:
        old = files(ROOT.parent / name)
        with (PRIVATE / (name + ".diff")).open("w", encoding="utf-8", newline="\n") as stream:
            rows = [inspect(a, b, note, stream) for a, b, note in pairs(old, current)]
        counts = verify(rows, old, current)
        report["baselines"][name] = dict(counts=counts, files=rows)
        print(name, counts)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    (REPORT/"comparison.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
