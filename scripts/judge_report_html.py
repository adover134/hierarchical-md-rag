"""채점 한 번의 기록을 사람이 보는 HTML 한 장(`<채점 폴더>/report.html`)으로 만든다.

순서: 채점 기록(시점, 이유, 직전 채점과의 차이, 채점자) → 점수 요약 → 질문별 상세(팀 보고서의 카드)
→ 채점자에게 보낸 prompt → 맨 밑에 시간과 비용(답변 단계별 지연시간, 채점 호출 비용).
저장된 파일만 읽고 점수를 바꾸지 않는다. 검색 지표와 지연시간은 실행 폴더가 이 컴퓨터에 있을 때만 채운다.

사용 예:
    python scripts/judge_report_html.py --round-dir eval_resources/claude_judge/round28
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_eval_report import STYLE, query_card  # noqa: E402
from claude_judge import AXES, RUNS_DIR, grader_items, load_results, read_json, read_meta  # noqa: E402

SYSTEM_NAMES = {"current_default": "two_stage", "current_multi_agent": "multi_agent"}
AXIS_NAMES = {"correctness": "Correctness", "answer_coverage": "Answer coverage",
              "faithfulness": "Faithfulness", "context_relevance": "Context relevance"}
STAGES = (("analyze_query", "질의 분석"), ("retrieve", "검색"), ("generate", "답변 생성"))
GRADER_NOTE = ("지시 파일, memory, git 상태, 도구는 붙지 않는다(`claude -p --safe-mode --tools \"\"`, 빈 폴더). "
               "Claude Code가 붙이는 계정 정보와 실행 환경 정보는 남는다. "
               "호출 기록에 haiku가 함께 남으면 Claude Code가 덧붙인 호출이며, 용도는 확인하지 못했다.")


def _esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def _mean(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def system_label(run: str | None, system: str | None) -> str:
    return f"{run or '(run 없음)'} · {SYSTEM_NAMES.get(system, system) or '(system 없음)'}"


def _sort_id(qid: str) -> tuple:
    return (qid[:1], int("".join(c for c in qid if c.isdigit()) or 0))


def collect(round_dir: Path, dataset: dict, runs_dir: Path = RUNS_DIR) -> list[dict]:
    """(run, system)마다 질문별 카드 자료와 평균. 점수는 이 채점의 results.json에서만 계산한다."""
    mapping = read_json(round_dir / "mapping.json")
    results = load_results(round_dir)
    items = {i["item_id"]: i for i in grader_items(round_dir)}
    groups: dict[tuple, dict] = {}
    for item_id, origin in mapping.items():
        if item_id not in results:
            continue
        run, system = origin.get("run"), origin.get("system")
        g = groups.get((run, system))
        if g is None:
            run_dir = runs_dir / run if run else None
            raw_path = run_dir / f"{system}_raw.json" if run_dir else None
            summary = read_json(run_dir / "summary.json", {}) if run_dir else {}
            sys_summary = summary.get("systems", {}).get(system, {})
            g = groups[(run, system)] = {
                "run": run, "system": system, "cards": [], "latencies": [],
                "raw": {(r["dataset"], r["id"]): r for r in read_json(raw_path, [])} if raw_path else {},
                "rows": {(r["dataset"], r["id"]): r for r in sys_summary.get("per_query", [])},
                "metrics": sys_summary.get("metrics", {}),
                "top_k": summary.get("top_k", 5),
            }
        key = (origin.get("dataset"), origin.get("id"))
        item, record, row, question = items[item_id], g["raw"].get(key, {}), g["rows"].get(key, {}), dataset.get(key, {})
        sources = [str(d.get("source", "")) for d in record.get("retrieved_docs") or []]
        memo = " · ".join(str(x) for x in (item_id, origin.get("kind"), origin.get("note")) if x)
        g["cards"].append({
            "id": key[1] or item_id, "question": item["question"], "query_type": question.get("query_type", "unknown"), "memo": memo,
            "expected_answer": item.get("expected_answer", ""), "generated_answer": item.get("generated_answer", ""),
            "judge_context": item.get("context", ""),
            **({"verification": item["검증 결과"]} if "검증 결과" in item else {}),
            **({"asked": {"asked": item["질문이 묻는 정보"], "enough": item.get("질문이 해결되는 조건", "")}} if "질문이 묻는 정보" in item else {}),
            **{ax: results[item_id][ax] for ax in AXES},
            "hit_position": row.get("source_hit_position"), "recall_at_k": row.get("source_recall"), "ndcg": row.get("source_ndcg"),
            "recall_at_k_chunk": row.get("chunk_recall"), "num_retrieved": len(sources),
            "ground_truth_sources": question.get("ground_truth", {}).get("sources", []),
            "retrieved_sources": list(dict.fromkeys(sources)),
        })
        if record.get("latencies") or record.get("wall_seconds") is not None:
            g["latencies"].append({**(record.get("latencies") or {}), "wall": record.get("wall_seconds")})
    out = []
    for (run, system), g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        g["cards"].sort(key=lambda q: _sort_id(str(q["id"])))
        g["avg"] = {ax: _mean([(q[ax] or {}).get("score") for q in g["cards"]]) for ax in AXES}
        out.append(g)
    return out


def _list(values: list[str]) -> str:
    return "<br>".join(_esc(v) for v in values) or "—"


def _record_section(round_dir: Path, meta: dict) -> str:
    changes = {part: list((meta.get("changes") or {}).get(part, [])) + list((meta.get("changes_manual") or {}).get(part, []))
               for part in ("채점기", "환경", "대상")}
    grader = meta.get("grader") or {}
    attached = meta.get("attached") or {}
    calls = meta.get("calls") or []
    target = meta.get("target") or {}
    restored = "" if meta.get("graded_at_source") in (None, "기록") else f" ({_esc(meta['graded_at_source'])})"
    rows = [
        ("채점", f"<code>{_esc(round_dir.name)}</code> ({_esc(meta.get('kind', ''))}, 버전 {_esc(meta.get('version', ''))})"),
        ("시점", _esc(meta.get("graded_at", "")) + restored),
        ("이유", _esc(meta.get("why") or "—")),
        ("직전 공식 채점", f"<code>{_esc(meta['prev'])}</code>" if meta.get("prev") else "—"),
        ("채점기 변경", _list(changes["채점기"])),
        ("환경 변경", _list(changes["환경"])),
        ("대상 변경", _list(changes["대상"])),
        ("대상", _list([f"{system_label(*k.split(':', 1))}: {n}개" for k, n in target.items()])),
        ("루브릭", _esc(meta.get("rubric") or "—")),
        ("채점자", _esc(f"Claude({grader.get('call', '')}), " + (", ".join(grader.get("models") or []) or "model 기록 없음"))
         + f", 호출 {len(calls)}회, batch {_esc(meta.get('batch_size', '—'))}문항씩"),
        ("채점 입력에 붙인 것", _list([f"{'원본 검증' if k == 'verify' else '질문만 보는 단계'}: {v}" for k, v in attached.items()])),
    ]
    if meta.get("base"):
        rows.insert(4, ("기준 채점", f"<code>{_esc(meta['base'])}</code>"))
    body = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return f'<div class="table-section"><h2>채점 기록</h2><table class="record-table">{body}</table></div>'


def _summary_section(groups: list[dict]) -> str:
    head = "".join(f"<th>{AXIS_NAMES[ax]}</th>" for ax in AXES)
    rows = []
    for g in groups:
        m = g["metrics"]
        rows.append(f"<tr><td>{_esc(system_label(g['run'], g['system']))}</td><td>{len(g['cards'])}</td>"
                    + "".join(f"<td>{_fmt(g['avg'][ax])}</td>" for ax in AXES)
                    + f"<td>{_fmt(m.get('source_recall_at_k'))}</td><td>{_fmt(m.get('source_ndcg'))}</td>"
                    + f"<td>{_fmt(m.get('chunk_recall_at_k'))}</td></tr>")
    return ('<div class="table-section"><h2>점수 요약 (5점 만점)</h2><table class="record-table">'
            f"<tr><th>run · 방식</th><th>문항</th>{head}<th>문서 Recall@5</th><th>문서 nDCG@N</th><th>chunk Recall@5</th></tr>"
            + "".join(rows) + "</table>"
            '<p class="note">검색 지표는 실행 폴더의 summary.json에서 읽는다. 없으면 —로 둔다.</p></div>')


def _cards_section(groups: list[dict]) -> str:
    parts = ['<div class="table-section"><h2>질문별 상세</h2>'
             '<button class="expand-all" onclick="toggleAll()">전체 펼치기/접기</button>']
    for g in groups:
        parts.append(f"<h3>{_esc(system_label(g['run'], g['system']))}</h3>")
        parts.append("".join(query_card(q, int(g["top_k"] or 5), show_latency=False) for q in g["cards"]))
    parts.append("</div>")
    return "".join(parts)


def _prompt_section(round_dir: Path, meta: dict) -> str:
    prompt = (round_dir / "prompt.md").read_text(encoding="utf-8") if (round_dir / "prompt.md").exists() else ""
    isolated = (meta.get("grader") or {}).get("call") == "격리 호출"
    note = meta.get("note") or (GRADER_NOTE if isolated else "Claude subagent가 채점 기준 파일과 batch 파일을 읽고 채점했다.")
    what = "system prompt(아래 전문)와 batch 하나의 항목 목록" if isolated else "채점 기준과 지시(아래 전문)와 batch 파일 하나의 항목 목록"
    return ('<div class="table-section"><h2>채점자에게 보낸 것</h2>'
            f'<p class="note">{what}(질문별 상세의 "채점 입력"들).</p><pre class="note">{_esc(note)}</pre>'
            f'<details class="grading-info"><summary>전문 (prompt.md)</summary><pre>{_esc(prompt)}</pre></details></div>')


def _cost_section(groups: list[dict], meta: dict) -> str:
    head = "".join(f"<th>{name}</th>" for _, name in STAGES)
    rows = []
    for g in groups:
        lat = g["latencies"]
        cells = "".join(f"<td>{_fmt(_mean([x.get(stage) for x in lat]), 2)}</td>" for stage, _ in STAGES)
        rows.append(f"<tr><td>{_esc(system_label(g['run'], g['system']))}</td><td>{len(lat)}</td>{cells}"
                    f"<td>{_fmt(_mean([x.get('wall') for x in lat]), 2)}</td></tr>")
    calls = meta.get("calls") or []
    cost = sum(c.get("cost_usd") or 0 for c in calls)
    tokens: dict[str, dict[str, int]] = {}
    for c in calls:
        for model, usage in (c.get("usage") or {}).items():
            t = tokens.setdefault(model, {})
            for k, v in usage.items():
                t[k] = t.get(k, 0) + (v or 0)
    token_rows = "".join(f"<tr><td>{_esc(m)}</td>" + "".join(f"<td>{t.get(k, 0):,}</td>" for k in
                         ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")) + "</tr>"
                         for m, t in sorted(tokens.items()))
    return ('<div class="latency-section"><h2>시간과 비용</h2>'
            '<h3>답변의 단계별 평균 지연시간 (문항 평균, 초)</h3><table class="record-table">'
            f"<tr><th>run · 방식</th><th>기록 있는 문항</th>{head}<th>문항 전체</th></tr>" + "".join(rows) + "</table>"
            '<p class="note">실행 폴더의 답변 기록에서 읽는다. 없으면 —로 둔다.</p>'
            f"<h3>채점 호출</h3><p>호출 {len(calls)}회, 비용 합계 ${cost:.2f}(Claude Code가 보고한 값)</p>"
            + ('<table class="record-table"><tr><th>model</th><th>input</th><th>output</th><th>cache read</th><th>cache 생성</th></tr>'
               + token_rows + "</table>" if token_rows else "")
            + "</div>")


EXTRA_STYLE = """
  .record-table { width: 100%; border-collapse: collapse; margin: 0.5rem 0 1rem; font-size: 0.85rem; }
  .record-table th, .record-table td { border-bottom: 1px solid var(--border); padding: 0.45rem 0.6rem; text-align: left; vertical-align: top; }
  .record-table th { color: var(--text2); font-weight: 600; white-space: nowrap; }
  .note { color: var(--text2); font-size: 0.8rem; }
  h3 { margin: 1.2rem 0 0.5rem; font-size: 1rem; }
"""


def build_report(round_dir: Path, dataset: dict, runs_dir: Path = RUNS_DIR) -> str:
    meta = read_meta(round_dir)
    groups = collect(round_dir, dataset, runs_dir)
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>채점 기록 · {_esc(round_dir.name)}</title>
<style>
{STYLE}{EXTRA_STYLE}</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>채점 기록 · {_esc(round_dir.name)}</h1>
    <p class="subtitle">심사: Claude({_esc((meta.get('grader') or {}).get('call', ''))}), 루브릭 {_esc(meta.get('rubric') or '—')}</p>
  </div>
  {_record_section(round_dir, meta)}
  {_summary_section(groups)}
  {_cards_section(groups)}
  {_prompt_section(round_dir, meta)}
  {_cost_section(groups, meta)}
</div>
<script>
let allOpen = false;
function toggleAll() {{
  allOpen = !allOpen;
  document.querySelectorAll('.query-card').forEach(c => allOpen ? c.classList.add('open') : c.classList.remove('open'));
}}
</script>
</body>
</html>
"""


def write_report(round_dir: Path, dataset: dict | None = None, runs_dir: Path = RUNS_DIR) -> Path:
    if dataset is None:
        from claude_judge import _load_dataset_items

        dataset = _load_dataset_items()
    path = round_dir / "report.html"
    path.write_text(build_report(round_dir, dataset, runs_dir), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round-dir", required=True)
    a = ap.parse_args()
    print(write_report(Path(a.round_dir)))


if __name__ == "__main__":
    main()
