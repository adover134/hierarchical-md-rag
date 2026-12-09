"""질문만 보는 단계(`scripts/judge_ask.py`)의 테스트."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from judge_agents import agent_body  # noqa: E402
from claude_judge import grader_items, read_meta, start_round, write_json  # noqa: E402
from judge_ask import ENOUGH_KEY, KEY, ask_questions, attach, load_questions  # noqa: E402

QUESTIONS = {"new20/m2": "납품기한은 언제인가요?", "new20/m1": "설치대수는 몇 기인가요?"}


def _reply(system, message, schema):
    return {item["id"]: {"asked": f"{item['question']} 묻는 것", "enough": " 알면 해결 "} for item in json.loads(message)}


def test_only_the_instruction_file_and_the_questions_are_sent():
    sent = []

    def ask(system, message, schema):
        sent.append((system, json.loads(message), schema))
        return _reply(system, message, schema)

    result = ask_questions(QUESTIONS, ask)
    [(system, message, schema)] = sent
    assert system == agent_body("rag-asker").rstrip("\n")
    assert [set(item) for item in message] == [{"id", "question"}] * 2
    assert [item["question"] for item in message] == ["설치대수는 몇 기인가요?", "납품기한은 언제인가요?"]
    assert schema["required"] == ["q01", "q02"] and schema["properties"]["q01"]["required"] == ["asked", "enough"]
    assert result["new20/m1"] == {"question": "설치대수는 몇 기인가요?", "asked": "설치대수는 몇 기인가요? 묻는 것", "enough": "알면 해결"}


def test_a_missing_or_empty_answer_is_refused():
    with pytest.raises(ValueError, match="q02"):
        ask_questions(QUESTIONS, lambda s, m, c: {"q01": {"asked": "a", "enough": "b"}, "q02": {"asked": "a", "enough": " "}})


def _round(tmp_path, question):
    rd = tmp_path / "round1"
    start_round(rd, [{"item_id": "j1", "question": question}], {"j1": {"dataset": "new20", "id": "m1"}}, batch_size=10)
    (tmp_path / "asked01").mkdir()
    write_json(tmp_path / "asked01" / "asked.json", ask_questions(QUESTIONS, _reply))
    return rd, tmp_path / "asked01" / "asked.json"


def test_attach_records_the_folder_and_the_grader_gets_both_fields(tmp_path):
    rd, asked = _round(tmp_path, QUESTIONS["new20/m1"])
    attach(rd, asked)
    assert read_meta(rd)["attached"] == {"asked": "asked01"}
    [item] = grader_items(rd)
    assert item[KEY] == "설치대수는 몇 기인가요? 묻는 것" and item[ENOUGH_KEY] == "알면 해결"


def test_attach_refuses_a_result_made_from_another_question(tmp_path):
    rd, asked = _round(tmp_path, "바뀐 질문")
    with pytest.raises(ValueError, match="m1"):
        attach(rd, asked)


def test_the_saved_result_covers_every_current_question():
    saved = json.loads((Path(__file__).resolve().parent.parent / "eval_resources" / "claude_judge" / "asked01" / "asked.json").read_text(encoding="utf-8"))
    questions = load_questions()
    assert len(questions) == 40
    assert {k: v["question"] for k, v in saved.items()} == questions
    assert all(v["asked"] and v["enough"] for v in saved.values())
