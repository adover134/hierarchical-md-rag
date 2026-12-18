"""Claude 채점의 내보내기와 채점 폴더 읽기.

생성은 로컬 gpt-oss:20b가 하고, 채점은 항상 Claude가 한다(`scripts/judge_grade.py`의 격리 호출).

  export  저장된 답변(`<run>/<system>_raw.json`)을 시스템·실행 식별 없이 섞어 채점 폴더를 만든다.

채점 폴더(`eval_resources/claude_judge/<회차>`)의 파일은 정보마다 한 곳에만 둔다.
  items.json    채점 입력(질문, 기대 답변, context, 생성 답변). 이름을 가린 번호만 있다
  mapping.json  번호 → (run, system, dataset, id, repeat)
  prompt.md     채점자에게 보낸 system prompt(루브릭 + 채점 지시)
  meta.json     시점, 이유, 루브릭 버전, 붙인 전처리 폴더(`attached`), batch 크기, 호출 기록, 직전 채점과의 차이
  results.json  번호 → 4개 축의 점수와 사유
  report.html   사람이 보는 채점 기록(`scripts/judge_report_html.py`)
원본 검증과 질문 단계의 결과는 복사하지 않고, 채점할 때 `attached`의 폴더에서 붙인다(`grader_batches`).
`run_experiment.py evaluate`는 이 폴더의 results.json에서 점수를 읽는다(`load_scores`).

사용 예:
    python scripts/claude_judge.py export --runs eval_20261129:current_default --out-dir eval_resources/claude_judge/round30
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from judge_agents import judge_sections  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "eval_resources" / "experiment_runs"
JUDGE_DIR = REPO_ROOT / "eval_resources" / "claude_judge"
DATASETS = ("eval_resources/eval_dataset_new20.yaml", "eval_resources/eval_dataset_new20_v2.yaml")
VERIFY_KEY = "검증 결과"
ASKED_KEY = "질문이 묻는 정보"
ENOUGH_KEY = "질문이 해결되는 조건"
AXES = ("correctness", "answer_coverage", "faithfulness", "context_relevance")
# 큰 번호는 프로젝트 버전이 바뀔 때만 올리고, 같은 프로젝트 버전 안의 변경은 소수점 뒤를 올린다.
RUBRIC_VERSION = "v6.3"
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})")
PHONE = re.compile(r"(?<![\d.-])(0(?:2|1[016789]|[3-6]\d|70|50\d))(\)\s?|\s?-\s?|\.)\d{3,4}([-.])\d{4}(?!\d)")


def rubric_text() -> str:
    """채점자가 읽는 `rubric.md`: `.claude/agents/rag-judge.md`의 루브릭 부분(팀 rubric 그대로 + 승인받은 추가 기준 5개)."""
    return judge_sections()[0]


def chunk_metadata(db_path: Path) -> dict[str, dict]:
    """DB의 chunk id별 metadata(읽기만 한다)."""
    import chromadb

    got = chromadb.PersistentClient(path=str(db_path)).get_collection("chunks").get(include=["metadatas"])
    return dict(zip(got["ids"], got["metadatas"]))


def shortcut_metadata(csv_path: Path) -> dict[str, dict]:
    """단축 경로 답의 문서(파일 이름)별 metadata. DB와 같이 `org`는 공고명, `project_name`은 기관명이다."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return {r["파일명"]: {"source": r["파일명"], "org": r["공고명"], "project_name": r["공고기관"]} for r in csv.DictReader(f)}


def _header(doc: dict, chunks: dict, rows: dict) -> str:
    """답변 모델의 prompt에 붙는 머리글과 같은 형식(src/graph/workflow.py의 `_build_context`)."""
    md = chunks.get(str(doc.get("chunk_id"))) or rows.get(doc.get("source")) or {}
    source = md.get("source") or doc.get("source") or "Unknown"
    page = doc.get("page")  # 검색 결과의 쪽 번호(prompt의 p.N)
    header = f"[{md.get('org', '')} - {source}{f' p.{page}' if page is not None else ''}]"
    project_name = md.get("project_name") or md.get("사업명")
    if project_name:
        header += f" | project={project_name}"
    if md.get("notice_num"):
        header += f" | notice={md['notice_num']}"
    return header


def _context(rec: dict, k: int, chunks: dict, rows: dict) -> str:
    texts = [f"{_header(d, chunks, rows)}\n{d.get('content', '')}"
             for d in (rec.get("retrieved_docs") or [])[:k] if d.get("content")]
    return "\n\n".join(p for p in (rec.get("evidence", ""), "\n\n".join(texts)) if p)


def build_items(
    records: dict[tuple[str, str], list[dict]], dataset_items: dict[tuple[str, str], dict], k: int, seed: int,
    chunks: dict | None = None, rows: dict | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """(run, system)별 기록을 하나로 합쳐 섞고 항목 번호를 새로 붙인다. 번호는 출처와 무관해서 채점자는 어느 시스템인지 알 수 없다."""
    collected: list[tuple[dict, dict]] = []
    for (run, system), recs in records.items():
        for rec in recs:
            item = dataset_items.get((rec.get("dataset"), rec.get("id")))
            if item is None or rec.get("error"):
                continue
            body = {
                "question": item["question"],
                "expected_answer": item.get("expected_answer", ""),
                "context": _context(rec, k, chunks or {}, rows or {}),
                "generated_answer": rec.get("answer", ""),
            }
            origin = {"run": run, "system": system, "dataset": rec["dataset"], "id": rec["id"], "repeat": rec.get("repeat", 1)}
            collected.append((body, origin))
    random.Random(seed).shuffle(collected)
    items, mapping = [], {}
    for n, (body, origin) in enumerate(collected, start=1):
        item_id = f"j{n:04d}"
        items.append({"item_id": item_id, **body})
        mapping[item_id] = origin
    return items, mapping


def split_batches(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def validate_results(results: dict[str, Any], expected_ids: list[str]) -> list[str]:
    """결과의 빠진 항목, 모르는 항목, 빠진 축, 0~5 정수가 아닌 점수를 문제 목록으로 돌려준다(비어 있으면 통과)."""
    problems = [f"빠진 항목 {i}" for i in expected_ids if i not in results]
    problems += [f"모르는 항목 {i}" for i in results if i not in set(expected_ids)]
    for item_id in expected_ids:
        entry = results.get(item_id)
        if not isinstance(entry, dict):
            continue
        for axis in AXES:
            node = entry.get(axis)
            if not isinstance(node, dict):
                problems.append(f"{item_id}: 축 {axis} 없음")
                continue
            score = node.get("score")
            if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 5:
                problems.append(f"{item_id}: {axis} 점수가 0~5 정수가 아님 ({score!r})")
            if not str(node.get("reason", "")).strip():
                problems.append(f"{item_id}: {axis} 근거 없음")
    return problems


def _load_dataset_items() -> dict[tuple[str, str], dict]:
    out = {}
    for path in DATASETS:
        name = Path(path).stem.replace("eval_dataset_", "")
        for q in yaml.safe_load((REPO_ROOT / path).read_text(encoding="utf-8")):
            out[(name, q["id"])] = q
    return out


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def mask_contacts(data: Any) -> Any:
    """문자열 안의 이메일은 `***@도메인`, 전화번호는 `043-***-****`로 가린다. dict와 list는 안쪽까지 본다."""
    if isinstance(data, str):
        return PHONE.sub(r"\1\2***\3****", EMAIL.sub(r"***@\1", data))
    if isinstance(data, dict):
        return {k: mask_contacts(v) for k, v in data.items()}
    return [mask_contacts(v) for v in data] if isinstance(data, list) else data


def write_json(path: Path, data: Any) -> None:
    """채점 폴더에 쓴다. 채점 기록은 공개되므로 연락처를 가린다."""
    path.write_text(json.dumps(mask_contacts(data), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def read_meta(round_dir: Path) -> dict:
    return read_json(round_dir / "meta.json", {})


def write_meta(round_dir: Path, meta: dict) -> None:
    write_json(round_dir / "meta.json", meta)


def base_prompt() -> str:
    """루브릭(`.claude/agents/rag-judge.md`) 뒤에 기본 채점 지시를 붙인 system prompt."""
    rubric, instruction = judge_sections()[:2]
    return f"{rubric.rstrip(chr(10))}\n\n## 채점 지시\n{instruction}"


def start_round(out: Path, items: list[dict], mapping: dict, batch_size: int, rubric: str = RUBRIC_VERSION) -> None:
    """채점 폴더를 만든다. 전처리 결과는 `judge_verify.py attach`, `judge_ask.py attach`로 붙인다."""
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "items.json", items)
    write_json(out / "mapping.json", mapping)
    (out / "prompt.md").write_text(base_prompt(), encoding="utf-8")
    write_meta(out, {**read_meta(out), "rubric": rubric, "batch_size": batch_size, "attached": {}})


def entry_key(origin: dict) -> str:
    return f"{origin['dataset']}/{origin['id']}"


def attach_source(round_dir: Path, kind: str, source_file: Path) -> None:
    """전처리 폴더(원본 검증 `verify`, 질문 단계 `asked`)를 채점 폴더에 연결한다. 붙이는 순서가 채점 입력의 key 순서다."""
    source_file = Path(source_file).resolve()
    if source_file.parent.parent != JUDGE_DIR.resolve() and source_file.parent.parent != round_dir.resolve().parent:
        raise ValueError(f"전처리 결과는 채점 폴더들과 같은 곳(<claude_judge>/<폴더>/)에 있어야 한다: {source_file}")
    data = read_json(source_file)
    mapping = read_json(round_dir / "mapping.json")
    questions = {i["item_id"]: i["question"] for i in read_json(round_dir / "items.json")}
    for item_id, origin in mapping.items():
        entry = data.get(entry_key(origin))
        if entry is None:
            raise ValueError(f"{entry_key(origin)}: {source_file.name}에 없다")
        if kind == "asked" and entry["question"] != questions[item_id]:
            raise ValueError(f"{origin['id']}: 질문이 달라 붙일 수 없다")
    meta = read_meta(round_dir)
    attached = meta.setdefault("attached", {})
    attached.pop(kind, None)
    attached[kind] = source_file.parent.name
    write_meta(round_dir, meta)


SOURCE_FILES = {"verify": "verification.json", "asked": "asked.json"}


def grader_items(round_dir: Path) -> list[dict]:
    """채점자가 받는 항목: items.json에 붙인 전처리 결과를 붙인 순서대로 더한 것."""
    meta, mapping = read_meta(round_dir), read_json(round_dir / "mapping.json")
    root = round_dir.parent
    sources = {kind: read_json(root / folder / SOURCE_FILES[kind]) for kind, folder in (meta.get("attached") or {}).items()}
    out = []
    for item in read_json(round_dir / "items.json"):
        item = dict(item)
        key = entry_key(mapping[item["item_id"]]) if sources else None
        for kind, data in sources.items():
            if kind == "verify":
                item[VERIFY_KEY] = data[key]["result"]
            else:
                item[ASKED_KEY] = data[key]["asked"]
                if "enough" in data[key]:
                    item[ENOUGH_KEY] = data[key]["enough"]
        out.append(item)
    return out


def grader_batches(round_dir: Path) -> list[tuple[str, str]]:
    """(batch 이름, 채점자에게 보내는 message). 한 번의 호출이 batch 하나를 채점한다."""
    size = read_meta(round_dir).get("batch_size", 10)
    return [(f"batch_{n:02d}", json.dumps(batch, ensure_ascii=False, indent=1))
            for n, batch in enumerate(split_batches(grader_items(round_dir), size), 1)]


def load_results(round_dir: Path) -> dict[str, Any]:
    return read_json(round_dir / "results.json", {})


def official_rounds(judge_dir: Path | None = None) -> list[Path]:
    """채점이 끝난 공식 채점(`round*`), 오래된 것부터."""
    judge_dir = judge_dir or JUDGE_DIR
    rows = []
    for d in judge_dir.glob("round*"):
        meta = read_meta(d)
        if meta.get("graded_at") and (d / "results.json").exists():
            rows.append((meta["graded_at"], d.name, d))
    return [d for *_, d in sorted(rows)]


def load_scores(run: str, system: str, round_name: str | None = None, judge_dir: Path | None = None) -> tuple[str, dict]:
    """(run, system)의 점수를 채점 폴더에서 읽는다. 기본은 그 답을 채점한 가장 최근 공식 채점이다.

    돌려주는 것: (채점 폴더 이름, {(dataset, id, repeat): 4개 축}).
    """
    judge_dir = judge_dir or JUDGE_DIR
    candidates = [judge_dir / round_name] if round_name else list(reversed(official_rounds(judge_dir)))
    for d in candidates:
        mapping = read_json(d / "mapping.json", {})
        results = load_results(d)
        scores = {(o["dataset"], o["id"], o.get("repeat", 1)): {ax: results[i][ax] for ax in AXES}
                  for i, o in mapping.items() if (o.get("run"), o.get("system")) == (run, system) and i in results}
        if scores:
            return d.name, scores
    raise LookupError(f"{run}:{system}를 채점한 공식 채점이 없다" + (f"({round_name})" if round_name else ""))


def cmd_export(a: argparse.Namespace) -> None:
    records = {}
    for spec in a.runs:
        run, system = spec.split(":", 1)
        records[(run, system)] = json.loads((RUNS_DIR / run / f"{system}_raw.json").read_text(encoding="utf-8"))
    data_index = Path(a.data_index)
    items, mapping = build_items(records, _load_dataset_items(), a.k, a.seed,
                                 chunks=chunk_metadata(data_index / "chroma_B"),
                                 rows=shortcut_metadata(data_index / "metadata.csv"))
    start_round(Path(a.out_dir), items, mapping, a.batch_size)
    print(f"항목 {len(items)}개 ({a.batch_size}개씩 채점), 출력 {a.out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--runs", nargs="+", required=True, help="<run-id>:<system> 형식")
    e.add_argument("--out-dir", required=True)
    e.add_argument("--batch-size", type=int, default=10)
    e.add_argument("--k", type=int, default=5, help="컨텍스트에 넣는 검색 청크 수(run_experiment의 top_k와 같게)")
    e.add_argument("--seed", type=int, default=20261102)
    e.add_argument("--data-index", default=str(REPO_ROOT / "data_index"), help="실행에 쓴 DB 폴더(머리글의 metadata를 읽는다)")
    e.set_defaults(fn=cmd_export)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
