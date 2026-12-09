"""격리 채점(`scripts/judge_grade.py`)의 테스트."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import judge_grade  # noqa: E402
from claude_judge import read_meta, start_round, write_json, write_meta  # noqa: E402
from judge_grade import batch_schema, grade_round, system_prompt  # noqa: E402

AXES = ("correctness", "answer_coverage", "faithfulness", "context_relevance")
PROMPT = '루브릭 전문\n\n## 채점 지시\n항목의 "질문이 묻는 정보"를 먼저 읽는다.\n'


def _round(tmp_path, ids=("j0001", "j0002", "j0003"), asked=True):
    rd = tmp_path / "round1"
    items = [{"item_id": i, "question": f"질문 {i}"} for i in ids]
    mapping = {i: {"run": "r", "system": "s", "dataset": "new20", "id": f"m{n}", "repeat": 1} for n, i in enumerate(ids, 1)}
    start_round(rd, items, mapping, batch_size=2)
    (rd / "prompt.md").write_text(PROMPT, encoding="utf-8")
    if asked:
        (tmp_path / "asked01").mkdir()
        write_json(tmp_path / "asked01" / "asked.json",
                   {f"new20/m{n}": {"question": f"질문 {i}", "asked": "값", "enough": "알면 해결"} for n, i in enumerate(ids, 1)})
        write_meta(rd, {**read_meta(rd), "attached": {"asked": "asked01"}})
    return rd


def _scores(items):
    return {i["item_id"]: {a: {"score": 5, "reason": "ok"} for a in AXES} for i in items}


def test_system_prompt_is_the_saved_prompt(tmp_path):
    assert system_prompt(_round(tmp_path)) == PROMPT


def test_schema_requires_every_item_and_every_axis():
    schema = batch_schema(["j0001", "j0002"])
    assert schema["required"] == ["j0001", "j0002"] and schema["additionalProperties"] is False
    item = schema["properties"]["j0001"]
    assert item["required"] == list(AXES)
    assert item["properties"]["correctness"]["properties"]["score"] == {"type": "integer", "minimum": 0, "maximum": 5}


def test_each_batch_is_sent_alone_with_the_attached_fields_and_scores_go_to_one_file(tmp_path):
    rd, sent = _round(tmp_path), []

    def ask(system, message, schema):
        sent.append((system, json.loads(message), schema["required"]))
        return _scores(json.loads(message))

    grade_round(rd, ask, workers=1)
    assert [s[2] for s in sent] == [["j0001", "j0002"], ["j0003"]]
    assert all(s[0] == PROMPT for s in sent)
    assert sent[0][1][0] == {"item_id": "j0001", "question": "질문 j0001", "질문이 묻는 정보": "값", "질문이 해결되는 조건": "알면 해결"}
    assert set(json.loads((rd / "results.json").read_text(encoding="utf-8"))) == {"j0001", "j0002", "j0003"}
    assert not (rd / "results").exists() and not (rd / "batches").exists()


def test_graded_items_are_kept_and_invalid_replies_are_not_written(tmp_path):
    rd, sent = _round(tmp_path), []
    kept = {"j0001": "kept", "j0002": "kept"}
    write_json(rd / "results.json", kept)

    def bad(system, message, schema):
        sent.append(schema["required"])
        return {}

    with pytest.raises(RuntimeError, match="batch_02"):
        grade_round(rd, bad, workers=1)
    assert sent == [["j0003"]]
    assert json.loads((rd / "results.json").read_text(encoding="utf-8")) == kept


def test_grading_stops_when_the_prompt_uses_what_the_question_asks_but_it_is_not_attached(tmp_path):
    rd, sent = _round(tmp_path, asked=False), []
    with pytest.raises(RuntimeError, match="j0001"):
        grade_round(rd, lambda *a: sent.append(a), workers=1)
    assert sent == []  # 한 batch도 보내지 않는다


def test_a_prompt_that_does_not_use_the_field_is_graded_without_it(tmp_path):
    rd = _round(tmp_path, ids=("j0001",), asked=False)
    (rd / "prompt.md").write_text("예전 지시문\n", encoding="utf-8")
    grade_round(rd, lambda system, message, schema: _scores(json.loads(message)), workers=1)
    assert "j0001" in json.loads((rd / "results.json").read_text(encoding="utf-8"))


def test_the_grader_call_has_no_instruction_files_no_tools_and_an_empty_folder(monkeypatch):
    seen = {}

    class Done:
        stdout = json.dumps({"structured_output": {"ok": 1}, "total_cost_usd": 0.1, "modelUsage": {"m": {"inputTokens": 3, "outputTokens": 4, "costUSD": 0.1}}})

    def run(cmd, **kwargs):
        seen.update(cmd=cmd, cwd=kwargs["cwd"], input=kwargs["input"], files=list(Path(kwargs["cwd"]).iterdir()))
        return Done()

    monkeypatch.setattr(judge_grade.subprocess, "run", run)
    calls = []
    assert judge_grade.claude_ask(calls)("지시", "항목", {"type": "object"}) == {"ok": 1}
    cmd = seen["cmd"]
    assert cmd[:3] == ["claude", "-p", "--safe-mode"] and cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--system-prompt") + 1] == "지시" and "--no-session-persistence" in cmd
    assert seen["input"] == "항목" and seen["files"] == [] and calls == [{"cost_usd": 0.1, "models": ["m"], "usage": {"m": {"inputTokens": 3, "outputTokens": 4}}}]
