"""Claude 채점 한 회차를 팀의 HTML 보고서(`scripts/build_eval_report.py`)로 만든다.

채점 입력(질문, 기대 답변, context, 생성 답변)과 채점 결과(4개 축 점수와 사유)를 문항별로 보여준다.
저장된 파일만 읽고 점수를 바꾸지 않는다. 회차 폴더 안에 (실행, 방식)마다
`report_<run>_<방식>.html`을 만든다. 채점 색인(`scripts/judge_index.py`)이 이 파일로 연결한다.

사용 예:
    python scripts/judge_report_html.py --round-dir eval_resources/claude_judge/round19
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from build_eval_report import build_html

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "eval_resources" / "experiment_runs"
AXES = ("correctness", "answer_coverage", "faithfulness", "context_relevance")
SYSTEM_NAMES = {"current_default": "two_stage", "current_multi_agent": "multi_agent"}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _mean(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def report_name(run: str | None, system: str | None) -> str:
    return f"report_{run or 'norun'}_{SYSTEM_NAMES.get(system, system) or 'nosystem'}.html"


def build_results(round_dir: Path, run: str | None, system: str | None, dataset: dict, runs_dir: Path = RUNS_DIR) -> dict:
    """한 회차의 한 (실행, 방식)을 팀의 `eval_results` 형식으로 바꾼다. `judge_context`는 채점자가 받은 context다.

    채점 점수와 평균은 이 회차의 results에서 계산한다(실행 폴더의 summary는 마지막으로 가져온 채점의 값이라 쓰지 않는다).
    검색 지표, 검색 문서, 시간은 실행 폴더가 이 컴퓨터에 있을 때만 채운다.
    """
    mapping = json.loads(_read(round_dir / "mapping.json"))
    items, scores, batch_of = {}, {}, {}
    for f in sorted((round_dir / "batches").glob("batch_*.json")):
        for item in json.loads(_read(f)):
            items[item["item_id"]], batch_of[item["item_id"]] = item, f.stem
    for f in sorted((round_dir / "results").glob("batch_*.json")):
        scores.update(json.loads(_read(f)))

    run_dir = runs_dir / run if run else None
    raw_path = run_dir / f"{system}_raw.json" if run_dir else None
    raw = {(r["dataset"], r["id"]): r for r in json.loads(_read(raw_path))} if raw_path and raw_path.exists() else {}
    summary = json.loads(_read(run_dir / "summary.json")) if run_dir and (run_dir / "summary.json").exists() else {}
    sys_summary = summary.get("systems", {}).get(system, {})
    metrics = sys_summary.get("metrics", {})
    rows = {(r["dataset"], r["id"]): r for r in sys_summary.get("per_query", [])}

    per_query = []
    for item_id, origin in mapping.items():
        if (origin.get("run"), origin.get("system")) != (run, system) or item_id not in scores:
            continue
        key = (origin.get("dataset"), origin.get("id"))
        item, record, row, question = items[item_id], raw.get(key, {}), rows.get(key, {}), dataset.get(key, {})
        sources = [str(d.get("source", "")) for d in record.get("retrieved_docs") or []]
        per_query.append({
            "id": key[1] or item_id, "question": item["question"], "query_type": question.get("query_type", "unknown"),
            "memo": f"{batch_of[item_id]} · {item_id}",
            "expected_answer": item.get("expected_answer", ""), "generated_answer": item.get("generated_answer", ""),
            "judge_context": item.get("context", ""),
            **({"verification": item["검증 결과"]} if "검증 결과" in item else {}),
            **({"asked": {"asked": item["질문이 묻는 정보"], "enough": item.get("질문이 해결되는 조건", "")}} if "질문이 묻는 정보" in item else {}),
            **{ax: scores[item_id][ax] for ax in AXES},
            "hit_position": row.get("source_hit_position"), "recall_at_k": row.get("source_recall"), "ndcg": row.get("source_ndcg"),
            "recall_at_k_chunk": row.get("chunk_recall"), "num_retrieved": len(sources),
            "csv_short_circuit": record.get("csv_short_circuit", False), "source_type": record.get("source_type", ""),
            "ground_truth_sources": question.get("ground_truth", {}).get("sources", []),
            "retrieved_sources": list(dict.fromkeys(sources)), "latencies": record.get("latencies", {}),
        })
    per_query.sort(key=lambda q: (q["id"][0], int("".join(c for c in q["id"] if c.isdigit()) or 0)))
    avg = {ax: _mean([(q[ax] or {}).get("score") for q in per_query]) for ax in AXES}
    label = f"{run or '(run 없음)'}_{SYSTEM_NAMES.get(system, system) or '(system 없음)'}"
    return {
        "summary": {
            "num_queries": len(per_query), "num_evaluated": len(per_query), "top_k": summary.get("top_k", 5),
            "avg_correctness": avg["correctness"], "avg_answer_coverage": avg["answer_coverage"],
            "avg_faithfulness": avg["faithfulness"], "avg_context_relevance": avg["context_relevance"],
            "recall_at_k_source": metrics.get("source_recall_at_k"), "ndcg_source": metrics.get("source_ndcg"),
            "recall_at_k_chunk": metrics.get("chunk_recall_at_k"), "num_chunk_labeled_queries": metrics.get("chunk_recall_labeled_n"),
        },
        "per_query": per_query,
        "meta": {
            "label": f"{label} · {round_dir.name}", "judge_model": "Claude(격리 호출, Opus)" if (round_dir / "calls.json").exists() else "Claude(subagent, Opus)",
            "generated": dt.date.today().isoformat(), "elapsed_seconds": "-", "insights": False,
            "rubric": _read(round_dir / "rubric.md"), "instruction": _read(round_dir / "instruction.txt"),
            "grader_note": _read(round_dir / "grader_note.txt"),
        },
    }


def write_reports(round_dir: Path, dataset: dict | None = None, runs_dir: Path = RUNS_DIR) -> list[Path]:
    """회차 폴더 안에 (실행, 방식)마다 HTML 보고서를 쓴다."""
    if dataset is None:
        from claude_judge import _load_dataset_items

        dataset = _load_dataset_items()
    mapping = json.loads(_read(round_dir / "mapping.json"))
    out = []
    for run, system in sorted({(o.get("run"), o.get("system")) for o in mapping.values()}, key=str):
        results = build_results(round_dir, run, system, dataset, runs_dir)
        if not results["per_query"]:
            continue
        page = build_html(results).replace("<\\/script>", "</script>")  # 팀 script의 main과 같은 후처리
        path = round_dir / report_name(run, system)
        path.write_text(page, encoding="utf-8")
        out.append(path)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round-dir", required=True)
    a = ap.parse_args()
    for path in write_reports(Path(a.round_dir)):
        print(path)


if __name__ == "__main__":
    main()
