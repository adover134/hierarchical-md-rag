"""채점 2단계: 격리한 Claude가 채점 폴더의 항목을 batch 단위로 채점한다.

채점자는 `claude -p`로 부른다. 지시 파일, memory, hook, git 상태, 도구 없이 빈 폴더에서
system prompt(`prompt.md`)와 batch 하나(`claude_judge.grader_batches`)만 받는다. 한 번의 호출이 batch 하나를 채점한다.

사용 예:
    python scripts/judge_grade.py --round-dir eval_resources/claude_judge/<round> --why "<이 채점을 한 이유>"

점수는 `results.json`, 호출 기록은 `meta.json`의 `calls`에 둔다. 모두 채점하면 `scripts/judge_index.py`로
meta.json(시점, 직전 채점, 차이)을 적고 색인을 다시 만든 뒤, 사람이 보는 채점 기록 `report.html`을 만든다.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from claude_judge import ASKED_KEY, AXES, grader_batches, load_results, read_meta, validate_results, write_json, write_meta  # noqa: E402


def system_prompt(round_dir: Path) -> str:
    return (round_dir / "prompt.md").read_text(encoding="utf-8")


def require_asked(round_dir: Path, batches: list[tuple[str, str]]) -> None:
    """채점 지시가 "질문이 묻는 정보"를 쓰는데 붙지 않은 항목이 있으면 채점하지 않는다(judge_ask.py attach)."""
    if f'"{ASKED_KEY}"' not in system_prompt(round_dir):
        return
    missing = [item["item_id"] for _, message in batches for item in json.loads(message) if not str(item.get(ASKED_KEY, "")).strip()]
    if missing:
        raise RuntimeError(f"'{ASKED_KEY}'가 없는 항목 {len(missing)}개: {missing[:5]}")


def batch_schema(item_ids: list[str]) -> dict:
    axis = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 5}, "reason": {"type": "string"}},
            "required": ["score", "reason"], "additionalProperties": False}
    item = {"type": "object", "properties": {a: axis for a in AXES}, "required": list(AXES), "additionalProperties": False}
    return {"type": "object", "properties": {i: item for i in item_ids}, "required": list(item_ids), "additionalProperties": False}


def claude_ask(calls: list[dict], model: str = "opus") -> Callable[[str, str, dict], dict]:
    """CLAUDE.md, memory, hook, MCP, 도구 없이 system prompt와 message만 보내는 호출. 호출마다의 사용량을 calls에 더한다."""

    def ask(system: str, message: str, schema: dict) -> dict:
        with tempfile.TemporaryDirectory(prefix="judge_grade_") as empty:
            done = subprocess.run(
                ["claude", "-p", "--safe-mode", "--system-prompt", system, "--tools", "", "--model", model,
                 "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(schema)],
                input=message, capture_output=True, text=True, cwd=empty, timeout=600, check=True)
        reply = json.loads(done.stdout)
        if reply.get("is_error") or not reply.get("structured_output"):
            raise RuntimeError(f"채점 호출 실패: {str(reply.get('result'))[:300]}")
        usage = reply.get("modelUsage") or {}
        calls.append({"cost_usd": reply.get("total_cost_usd"), "models": list(usage),
                      "usage": {m: {k: u.get(k) for k in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens") if k in u} for m, u in usage.items()}})
        return reply["structured_output"]

    return ask


def grade_round(round_dir: Path, ask: Callable[[str, str, dict], dict], workers: int = 4) -> None:
    """results.json에 없는 batch만 채점한다. 검증을 통과하지 못한 응답은 쓰지 않고, 끝에 실패한 batch를 알린다."""
    system = system_prompt(round_dir)
    batches = grader_batches(round_dir)
    require_asked(round_dir, batches)
    results = load_results(round_dir)
    todo = [(name, message) for name, message in batches if not all(i["item_id"] in results for i in json.loads(message))]
    failed: list[str] = []
    lock = threading.Lock()

    def one(job: tuple[str, str]) -> None:
        name, message = job
        ids = [item["item_id"] for item in json.loads(message)]
        try:
            reply = ask(system, message, batch_schema(ids))
            problems = validate_results(reply, ids)
        except Exception as e:  # 한 batch의 실패가 다른 batch의 결과를 버리지 않게 한다
            problems = [str(e)]
        with lock:
            if problems:
                failed.append(f"{name}: {problems[:3]}")
                return
            results.update({i: reply[i] for i in ids})
            write_json(round_dir / "results.json", dict(sorted(results.items())))
        print(name, f"{len(ids)}항목", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    if failed:
        raise RuntimeError("채점 실패:\n  " + "\n  ".join(sorted(failed)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round-dir", required=True)
    ap.add_argument("--model", default="opus")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--why", help="이 채점을 한 이유(한 줄). 채점 색인에 들어간다")
    ap.add_argument("--base", help="채점기 시험(probe)이 기준으로 삼은 공식 채점")
    a = ap.parse_args()
    round_dir = Path(a.round_dir)
    calls: list[dict] = []
    try:
        grade_round(round_dir, claude_ask(calls, a.model), a.workers)
    finally:
        if calls:
            meta = read_meta(round_dir)
            write_meta(round_dir, {**meta, "calls": meta.get("calls", []) + calls})
    import judge_index
    import judge_report_html

    judge_index.record(round_dir, a.why, a.base)
    judge_index.build()
    print(judge_report_html.write_report(round_dir))


if __name__ == "__main__":
    main()
