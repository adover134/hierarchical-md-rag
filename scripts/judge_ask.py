"""채점 전 단계: 질문만 보고 사용자가 묻는 정보를 정해, 채점 항목에 붙인다.

정하는 쪽은 질문 말고는 받지 않는다(기대 답변, context, 생성 답변 없음). 지시문은 `.claude/agents/rag-asker.md`.

사용 예:
    python scripts/judge_ask.py run --out eval_resources/claude_judge/<name>/asked.json
    python scripts/judge_ask.py attach --round-dir eval_resources/claude_judge/<round> --asked <asked.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from claude_judge import DATASETS, REPO_ROOT  # noqa: E402
from judge_agents import agent_body  # noqa: E402
from judge_grade import claude_ask  # noqa: E402

KEY = "질문이 묻는 정보"
ENOUGH_KEY = "질문이 해결되는 조건"


def load_questions(root: Path = REPO_ROOT) -> dict[str, str]:
    """`<dataset>/<id>` -> 질문."""
    out = {}
    for rel in DATASETS:
        dataset = Path(rel).stem.replace("eval_dataset_", "")
        for q in yaml.safe_load((root / rel).read_text(encoding="utf-8")):
            out[f"{dataset}/{q['id']}"] = q["question"]
    return out


def ask_questions(questions: dict[str, str], ask: Callable[[str, str, dict], dict]) -> dict[str, dict]:
    ids = {f"q{n:02d}": key for n, key in enumerate(sorted(questions), 1)}
    text = {"type": "string"}
    one = {"type": "object", "properties": {"asked": text, "enough": text}, "required": ["asked", "enough"], "additionalProperties": False}
    schema = {"type": "object", "properties": {i: one for i in ids}, "required": list(ids), "additionalProperties": False}
    message = json.dumps([{"id": i, "question": questions[key]} for i, key in ids.items()], ensure_ascii=False, indent=1)
    reply = ask(agent_body("rag-asker").rstrip("\n"), message, schema)
    missing = [i for i in ids if not all(str(reply.get(i, {}).get(f, "")).strip() for f in ("asked", "enough"))]
    if missing:
        raise ValueError(f"빠진 질문: {missing}")
    return {key: {"question": questions[key], **{f: reply[i][f].strip() for f in ("asked", "enough")}} for i, key in ids.items()}


def attach(round_dir: Path, asked: dict[str, dict]) -> None:
    mapping = json.loads((round_dir / "mapping.json").read_text(encoding="utf-8"))
    for path in sorted((round_dir / "batches").glob("batch_*.json")):
        items = json.loads(path.read_text(encoding="utf-8"))
        for item in items:
            origin = mapping[item["item_id"]]
            entry = asked[f"{origin['dataset']}/{origin['id']}"]
            if entry["question"] != item["question"]:
                raise ValueError(f"{origin['id']}: 질문이 달라 붙일 수 없다")
            item[KEY] = entry["asked"]
            if "enough" in entry:
                item[ENOUGH_KEY] = entry["enough"]
        path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--model", default="opus")
    t = sub.add_parser("attach")
    t.add_argument("--round-dir", required=True)
    t.add_argument("--asked", required=True)
    a = ap.parse_args()
    if a.cmd == "attach":
        attach(Path(a.round_dir), json.loads(Path(a.asked).read_text(encoding="utf-8")))
        print(f"'{KEY}'를 붙임 → {a.round_dir}")
        return
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    calls: list[dict] = []
    result = ask_questions(load_questions(), claude_ask(calls, a.model))
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (out.parent / "calls.json").write_text(json.dumps(calls, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"질문 {len(result)}개 → {out}")


if __name__ == "__main__":
    main()
