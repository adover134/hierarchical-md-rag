"""채점 기록의 메타데이터(`meta.json`)와 버전별 색인.

채점 폴더(`eval_resources/claude_judge/<폴더>`)마다 `meta.json`을 둔다.
- 채점 시점, 프로젝트 버전, 직전 공식 채점, 직전과의 차이(채점기, 환경, 대상)를 담는다.
- 직전 공식 채점은 시점이 가장 가까운 앞의 `round*`다. 채점기 시험(`probe_*`)과 전처리(`asked*`, `verify*`)는 공식 흐름에 끼지 않는다.

색인은 버전마다 한 파일이다(`index/v1.4.2.md`).
- 첫 줄의 초기 상태는 직전 버전의 마지막 공식 채점이다. 그 뒤로 그 버전의 채점만 적는다.
- 아직 tag가 없는 버전의 채점은 `version: "next"`로 두고 `index/next.md`에 적는다. release할 때 `release`로 버전을 붙인다.
- 버전이 바뀌면 이전 버전의 채점 폴더와 색인은 `release_multi_agent/<버전>` branch에만 남기고 지운다(`prune`).

사용 예:
    python scripts/judge_index.py record --round-dir eval_resources/claude_judge/round30 --why "답변 지시 변경 뒤 재실행"
    python scripts/judge_index.py build
    python scripts/judge_index.py release --version v1.4.3   # tag를 붙인 뒤. 그 버전의 색인을 만든다
    python scripts/judge_index.py prune --dry-run            # release branch를 만든 뒤 이전 버전 폴더를 지운다
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
JUDGE_DIR = REPO_ROOT / "eval_resources" / "claude_judge"
INDEX_DIR = JUDGE_DIR / "index"
HISTORY = REPO_ROOT / "eval_resources" / "eval_history.jsonl"
KST = timezone(timedelta(hours=9))
NEXT = "next"
VERIFY_KEY = "검증 결과"
ASKED_KEY = "질문이 묻는 정보"  # judge_ask.KEY와 같다
AUTO_KEYS = ("rubric", "grader", "target")  # record가 매번 다시 계산하는 칸


def kind_of(name: str) -> str:
    if name.startswith("round"):
        return "공식"
    if name.startswith("probe"):
        return "시험"
    return "전처리"


def _sort_key(name: str) -> tuple:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name))


def _hash(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else None


def _items(round_dir: Path) -> list[dict]:
    return [item for p in sorted((round_dir / "batches").glob("batch_*.json"))
            for item in json.loads(p.read_text(encoding="utf-8"))]


def _match_source(round_dir: Path, items: list[dict], key: str, file_name: str, field: str) -> str | None:
    """batch에 붙은 값이 어느 전처리 폴더의 것인지 내용으로 찾는다."""
    mapping_path = round_dir / "mapping.json"
    attached = [i for i in items if key in i]
    if not attached or not mapping_path.exists():
        return None
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    for src in sorted(JUDGE_DIR.glob(f"*/{file_name}"), key=lambda p: _sort_key(p.parent.name), reverse=True):
        data = json.loads(src.read_text(encoding="utf-8"))
        ok = True
        for item in attached:
            origin = mapping.get(item["item_id"], {})
            entry = data.get(f"{origin.get('dataset')}/{origin.get('id')}")
            if entry is None or entry.get(field) != item[key]:
                ok = False
                break
        if ok:
            return src.parent.name
    return "알 수 없음"


def collect(round_dir: Path) -> dict:
    """폴더의 파일에서 자동으로 알 수 있는 값."""
    items = _items(round_dir) if (round_dir / "batches").exists() else []
    calls_path = round_dir / "calls.json"
    calls = json.loads(calls_path.read_text(encoding="utf-8")) if calls_path.exists() else []
    version_file = round_dir / "rubric_version.txt"
    target: Counter = Counter()
    if (round_dir / "mapping.json").exists():
        for v in json.loads((round_dir / "mapping.json").read_text(encoding="utf-8")).values():
            target[f"{v.get('run') or '(run 없음)'}:{v.get('system') or '(system 없음)'}"] += 1
    return {
        "rubric": version_file.read_text(encoding="utf-8").strip() if version_file.exists() else ("v1" if items else None),
        "grader": {
            "call": "격리 호출" if calls else "subagent",
            "models": sorted({m for c in calls for m in c.get("models", [])}),
            "verify": _match_source(round_dir, items, VERIFY_KEY, "verification.json", "result"),
            "asked": _match_source(round_dir, items, ASKED_KEY, "asked.json", "asked"),
            "rubric_sha": _hash(round_dir / "rubric.md"),
            "instruction_sha": _hash(round_dir / "instruction.txt"),
        },
        "target": dict(sorted(target.items())),
    }


def _run_commit(run_id: str) -> str | None:
    if not HISTORY.exists():
        return None
    for line in HISTORY.read_text(encoding="utf-8").splitlines():
        if line.strip() and (row := json.loads(line)).get("run_id") == run_id:
            return row.get("commit")
    return None


def diff(prev: dict | None, cur: dict, seen_runs: set[str] = frozenset()) -> dict[str, list[str]]:
    """직전 공식 채점과 자동으로 비교할 수 있는 차이. seen_runs는 앞선 공식 채점이 이미 채점한 run이다."""
    out: dict[str, list[str]] = {"채점기": [], "환경": [], "대상": []}
    if prev is None:
        out["대상"].append(target_text(cur["target"]))
        return out
    pg, cg = prev["grader"], cur["grader"]
    if prev["rubric"] != cur["rubric"]:
        out["채점기"].append(f"루브릭 {prev['rubric']} → {cur['rubric']}")
    elif pg["rubric_sha"] != cg["rubric_sha"]:
        out["채점기"].append("루브릭 글 변경(버전 번호 같음)")
    if pg["instruction_sha"] != cg["instruction_sha"]:
        out["채점기"].append("채점 지시 변경")
    for key, label in (("verify", "원본 검증"), ("asked", "질문 단계")):
        if pg[key] != cg[key]:
            out["채점기"].append(f"{label} {pg[key] or '없음'} → {cg[key] or '없음'}")
    if pg["call"] != cg["call"]:
        out["채점기"].append(f"채점 호출 {pg['call']} → {cg['call']}")
    if pg["models"] and cg["models"] and pg["models"] != cg["models"]:
        out["채점기"].append(f"채점 model {', '.join(pg['models'])} → {', '.join(cg['models'])}")
    for run in sorted(_runs(cur) - set(seen_runs)):
        commit = _run_commit(run)
        out["환경"].append(f"새로 만든 답변 {run}" + (f"(commit {commit})" if commit else ""))
    if set(prev["target"]) != set(cur["target"]):
        out["대상"].append(target_text(cur["target"]))
    return out


def _runs(meta: dict) -> set[str]:
    return {t.split(":")[0] for t in meta.get("target", {}) if not t.startswith("(")}


def target_text(target: dict[str, int]) -> str:
    """run마다 system과 항목 수를 한 줄로 줄인다."""
    by_run: dict[str, list[tuple[str, int]]] = {}
    for key, n in target.items():
        run, system = key.split(":", 1)
        by_run.setdefault(run, []).append((system, n))
    parts = []
    for run, systems in by_run.items():
        counts = {n for _, n in systems}
        if run.startswith("("):
            parts.append(f"run 기록 없는 항목 {sum(n for _, n in systems)}개")
        elif len(counts) == 1:
            parts.append(f"{run}: {', '.join(s for s, _ in systems)} ({'각 ' if len(systems) > 1 else ''}{counts.pop()}개)")
        else:
            parts.append(f"{run}: {', '.join(f'{s} {n}개' for s, n in systems)}")
    return "; ".join(parts)


def load_all() -> dict[str, dict]:
    metas = {}
    for p in JUDGE_DIR.glob("*/meta.json"):
        metas[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
    return metas


def previous_official(metas: dict[str, dict], name: str, graded_at: str) -> str | None:
    before = [(m["graded_at"], _sort_key(n), n) for n, m in metas.items()
              if n != name and kind_of(n) == "공식" and (m["graded_at"], _sort_key(n)) < (graded_at, _sort_key(name))]
    return max(before)[2] if before else None


def record(round_dir: Path, why: str | None = None, base: str | None = None) -> dict:
    """채점이 끝난 폴더의 meta.json을 만들거나 자동 칸을 갱신한다. 사람이 쓴 칸(why, 수동 변경)은 남긴다."""
    path = round_dir / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    name = round_dir.name
    meta.setdefault("round", name)
    meta.setdefault("kind", kind_of(name))
    meta.setdefault("version", NEXT)
    meta.setdefault("graded_at", datetime.now(KST).isoformat(timespec="seconds"))
    meta.setdefault("graded_at_source", "기록")
    if meta["kind"] != "전처리":
        meta.update(collect(round_dir))
    metas = load_all()
    metas[name] = meta
    if meta["kind"] == "공식":
        meta["prev"] = previous_official(metas, name, meta["graded_at"])
        seen = set().union(*(_runs(m) for n, m in metas.items() if kind_of(n) == "공식"
                             and (m["graded_at"], _sort_key(n)) < (meta["graded_at"], _sort_key(name))))
        meta["changes"] = diff(metas.get(meta["prev"]), meta, seen)
    if base:
        meta["base"] = base
    if why:
        meta["why"] = why
    meta.setdefault("why", "")
    if meta["kind"] != "전처리":
        meta.setdefault("changes_manual", {"채점기": [], "환경": [], "대상": []})
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return meta


def tag_order() -> list[str]:
    out = subprocess.run(["git", "tag", "--list", "v*", "--sort=v:refname"], cwd=REPO_ROOT,
                         capture_output=True, text=True, check=True).stdout.split()
    return out


def _cell(values: list[str]) -> str:
    return "<br>".join(v.replace("|", "\\|").replace("~", "\\~") for v in values) or "—"


def _changes(meta: dict, part: str) -> list[str]:
    return list(meta.get("changes", {}).get(part, [])) + list(meta.get("changes_manual", {}).get(part, []))


def _reports(name: str) -> str:
    """회차 폴더의 HTML 보고서 링크(색인 파일은 index/ 안에 있다)."""
    files = sorted((JUDGE_DIR / name).glob("report_*.html"))
    return "<br>".join(f"[{f.stem.removeprefix('report_')}](../{name}/{f.name})" for f in files) or "—"


def _date(meta: dict) -> str:
    mark = "" if meta.get("graded_at_source") == "기록" else " (복원)"
    return meta["graded_at"][:10] + mark


def render_version(version: str, rows: list[dict], baseline: tuple[str, str] | None, metas: dict[str, dict]) -> str:
    official = [m for m in rows if m["kind"] == "공식"]
    probes = [m for m in rows if m["kind"] == "시험"]
    prep = [m for m in rows if m["kind"] == "전처리"]
    title = "다음 버전(tag 전)" if version == NEXT else version
    lines = [f"# 채점 색인: {title}", "",
             "`scripts/judge_index.py`가 만든다.", ""]
    if baseline:
        lines.append(f"- **초기 상태**: `{baseline[1]}` ({baseline[0]}의 마지막 공식 채점)")
    else:
        lines.append("- **초기 상태**: 없음(첫 채점)")
    last = official[-1]["round"] if official else (baseline[1] if baseline else None)
    lines.append(f"- **마지막 공식 채점**: `{last}`" + ("" if official else " (이 버전에서는 채점하지 않음)") if last else "- **마지막 공식 채점**: 없음")
    if any(m.get("graded_at_source") != "기록" for m in rows):
        lines.append("- (복원): 시점은 그 폴더를 추가한 commit 날짜이고, 변경 내용은 문서에서 복원했다.")
    lines.append("")
    if official or baseline:
        lines += ["## 공식 채점", "", "| 시점 | 채점 | 직전 | 루브릭 | 채점기 변경 | 환경 변경 | 대상 | 이유 | 결과(HTML) |", "|---|---|---|---|---|---|---|---|---|"]
    if baseline:
        b = metas[baseline[1]]
        lines.append(f"| {_date(b)} | `{b['round']}` (초기 상태) | — | {b['rubric']} | — | — | — | {baseline[0]}의 마지막 공식 채점 | {_reports(b['round'])} |")
    if official:
        for m in official:
            lines.append(f"| {_date(m)} | `{m['round']}` | {('`' + m['prev'] + '`') if m.get('prev') else '—'} | {m['rubric']} | "
                         f"{_cell(_changes(m, '채점기'))} | {_cell(_changes(m, '환경'))} | {_cell(_changes(m, '대상'))} | {_cell([m['why']] if m.get('why') else [])} | {_reports(m['round'])} |")
    if official or baseline:
        lines.append("")
    if probes:
        lines += ["## 채점기 시험", "",
                  "| 시점 | 시험 | 기준 채점 | 루브릭 | 시험한 것 | 결과(HTML) |", "|---|---|---|---|---|---|"]
        for m in probes:
            lines.append(f"| {_date(m)} | `{m['round']}` | {('`' + m['base'] + '`') if m.get('base') else '—'} | {m['rubric']} | {_cell([m['why']] if m.get('why') else [])} | {_reports(m['round'])} |")
        lines.append("")
    if prep:
        used = {}
        for n, m in metas.items():
            for key in ("verify", "asked"):
                src = (m.get("grader") or {}).get(key)
                if src:
                    used.setdefault(src, []).append(n)
        lines += ["## 전처리(원본 검증, 질문 단계)", "", "| 시점 | 폴더 | 내용 | 쓴 채점 |", "|---|---|---|---|"]
        for m in prep:
            users = sorted(used.get(m["round"], []), key=_sort_key)
            lines.append(f"| {_date(m)} | `{m['round']}` | {_cell([m['why']] if m.get('why') else [])} | {_cell(['`' + u + '`' for u in users])} |")
        lines.append("")
    return "\n".join(lines)


RELEASE_PREFIX = "release_multi_agent/"
KEEP_FILE = "keep.json"  # 버전이 바뀌어도 지우지 않는 폴더와 그 이유(지금 code나 절차가 쓰는 것)


def _ordered_versions(metas: dict[str, dict]) -> list[str]:
    tags = tag_order()
    versions = tags + [NEXT]
    unknown = sorted({m["version"] for m in metas.values()} - set(versions))
    if unknown:
        raise ValueError(f"tag에 없는 버전: {unknown}")
    return versions


def baseline_of(version: str, metas: dict[str, dict]) -> tuple[str, str] | None:
    """그 버전의 초기 상태: 앞선 버전들 중 마지막 버전의 마지막 공식 채점."""
    versions = _ordered_versions(metas)
    earlier = versions[:versions.index(version)]
    for v in reversed(earlier):
        official = sorted((m for n, m in metas.items() if m["version"] == v and kind_of(n) == "공식"),
                          key=lambda m: (m["graded_at"], _sort_key(m["round"])))
        if official:
            return v, official[-1]["round"]
    return None


def build(versions: list[str] | None = None) -> list[Path]:
    """버전 색인을 만든다. 기본은 지금 개발 중인 버전(`next`)과 README만 만든다."""
    metas = load_all()
    INDEX_DIR.mkdir(exist_ok=True)
    written = []
    for version in versions or [NEXT]:
        rows = sorted((m for m in metas.values() if m["version"] == version), key=lambda m: (m["graded_at"], _sort_key(m["round"])))
        path = INDEX_DIR / f"{version}.md"
        path.write_text(render_version(version, rows, baseline_of(version, metas), metas) + "\n", encoding="utf-8")
        written.append(path)
    keep = _keep()
    lines = ["# 채점 색인", "",
             "| 색인 | 초기 상태 |", "|---|---|"]
    for f in sorted(INDEX_DIR.glob("*.md"), key=lambda f: _sort_key(f.stem)):
        if f.name != "README.md":
            b = baseline_of(f.stem, metas)
            lines.append(f"| [{'다음(tag 전)' if f.stem == NEXT else f.stem}]({f.name}) | {('`' + b[1] + '` (' + b[0] + ')') if b else '—'} |")
    if keep:
        lines += ["", "**남긴 폴더** (`keep.json`)", ""]
        lines += [f"- `{n}`: {why}" for n, why in keep.items()]
    (INDEX_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(INDEX_DIR / "README.md")
    return written


def _keep() -> dict[str, str]:
    path = JUDGE_DIR / KEEP_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def release(version: str) -> list[str]:
    """tag 전(`next`)으로 둔 채점에 버전을 붙이고 그 버전의 색인을 만든다."""
    changed = []
    for p in JUDGE_DIR.glob("*/meta.json"):
        meta = json.loads(p.read_text(encoding="utf-8"))
        if meta["version"] == NEXT:
            meta["version"] = version
            p.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            changed.append(p.parent.name)
    build([version])
    return sorted(changed, key=_sort_key)


def prune_plan() -> tuple[list[str], list[str]]:
    """버전이 바뀐 뒤 지울 폴더와 남길 폴더. 남기는 것: 다음 버전의 초기 상태, 지금 버전의 채점,
    그 채점이 쓴 원본 검증·질문 단계·기준 채점, keep.json의 폴더."""
    metas = load_all()
    keep = {n for n, m in metas.items() if m["version"] == NEXT} | set(_keep())
    base = baseline_of(NEXT, metas)
    if base:
        keep.add(base[1])
    for n in list(keep):
        m = metas.get(n, {})
        keep |= {v for v in ((m.get("grader") or {}).get("verify"), (m.get("grader") or {}).get("asked"), m.get("base")) if v and v in metas}
    folders = sorted((d.name for d in JUDGE_DIR.iterdir() if d.is_dir() and d.name != "index" and not d.name.startswith(".")), key=_sort_key)
    return [n for n in folders if n not in keep], [n for n in folders if n in keep]


def prune() -> list[str]:
    import shutil

    remove, _ = prune_plan()
    for n in remove:
        shutil.rmtree(JUDGE_DIR / n)
    for f in INDEX_DIR.glob("*.md"):
        if f.stem not in (NEXT, "README"):
            f.unlink()
    build()
    return remove


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="채점 폴더의 meta.json을 만들거나 갱신한다")
    r.add_argument("--round-dir", required=True)
    r.add_argument("--why", help="이 채점을 한 이유(한 줄)")
    r.add_argument("--base", help="채점기 시험이 기준으로 삼은 공식 채점")
    b = sub.add_parser("build", help="색인을 다시 만든다(기본: 지금 버전)")
    b.add_argument("--versions", nargs="*")
    rel = sub.add_parser("release", help="tag 전 채점에 버전을 붙이고 그 버전의 색인을 만든다")
    rel.add_argument("--version", required=True)
    pr = sub.add_parser("prune", help="release branch를 만든 뒤 이전 버전의 채점 폴더와 색인을 지운다")
    pr.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "record":
        meta = record(Path(a.round_dir), a.why, a.base)
        print(json.dumps({k: meta.get(k) for k in ("round", "version", "graded_at", "prev", "changes")}, ensure_ascii=False, indent=1))
        build()
    elif a.cmd == "build":
        for p in build(a.versions):
            print(p.relative_to(REPO_ROOT))
    elif a.cmd == "release":
        print("버전을 붙인 채점:", ", ".join(release(a.version)) or "없음")
    elif a.dry_run:
        remove, keep = prune_plan()
        print("지울 폴더:", ", ".join(remove) or "없음")
        print("남길 폴더:", ", ".join(keep))
    else:
        print("지운 폴더:", ", ".join(prune()) or "없음")


if __name__ == "__main__":
    main()
