"""채점 가드(`scripts/run_experiment.py`)의 테스트: 점수는 Claude 채점 폴더에서만 읽고, 없으면 gpt-oss로 대신 채점하지 않고 멈춘다."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import claude_judge  # noqa: E402
from run_experiment import load_claude_scores  # noqa: E402

AXES = ("correctness", "answer_coverage", "faithfulness", "context_relevance")


def _graded(root, name, graded_at, score, run="r1"):
    d = root / name
    d.mkdir(parents=True)
    claude_judge.write_json(d / "mapping.json", {"j1": {"run": run, "system": "s", "dataset": "new20", "id": "m1", "repeat": 1}})
    claude_judge.write_json(d / "results.json", {"j1": {a: {"score": score, "reason": "x"} for a in AXES}})
    claude_judge.write_json(d / "meta.json", {"graded_at": graded_at})


def test_scores_come_from_the_latest_official_grading_unless_one_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_judge, "JUDGE_DIR", tmp_path)
    _graded(tmp_path, "round1", "2026-01-01T00:00:00+09:00", 3)
    _graded(tmp_path, "round2", "2026-01-02T00:00:00+09:00", 5)
    _graded(tmp_path, "probe_x", "2026-01-03T00:00:00+09:00", 1)  # 채점기 시험은 읽지 않는다
    name, scores = load_claude_scores("r1", "s")
    assert name == "round2" and scores[("new20", "m1", 1)]["correctness"]["score"] == 5
    assert load_claude_scores("r1", "s", "round1")[1][("new20", "m1", 1)]["correctness"]["score"] == 3


def test_missing_grading_stops_instead_of_grading_with_the_local_model(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_judge, "JUDGE_DIR", tmp_path)
    with pytest.raises(SystemExit) as exc:
        load_claude_scores("r1", "s")
    assert "claude_judge.py" in str(exc.value)


def test_trace_records_llm_calls_and_postprocess_without_changing_results():
    from types import SimpleNamespace

    from run_experiment import install_trace

    class Chat:
        model_name = "m"

        def _generate(self, messages, *a, **k):
            gen = SimpleNamespace(text="초안", message=SimpleNamespace(response_metadata={"finish_reason": "stop"}))
            return SimpleNamespace(generations=[gen])

    class Bot:
        @staticmethod
        def _compact_answer_sections(answer, style="concise"):
            return answer.split("\n")[0]

        def _polish_answer_with_llm(self, answer):
            return answer + "!"

    trace: list = []
    install_trace(Chat, Bot, trace)
    msgs = [SimpleNamespace(type="human", content="질문")]
    assert Chat()._generate(msgs).generations[0].text == "초안"
    assert Bot._compact_answer_sections("a\nb") == "a"
    assert Bot()._polish_answer_with_llm("x") == "x!"
    assert [t["stage"] for t in trace] == ["llm", "_compact_answer_sections", "_polish_answer_with_llm"]
    assert trace[0]["input"] == [{"role": "human", "content": "질문"}] and trace[0]["finish_reason"] == "stop"
