"""채점 기록 HTML(`scripts/judge_report_html.py`)과 그것이 쓰는 팀 보고서 카드(`scripts/build_eval_report.py`)의 테스트."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from build_eval_report import query_card  # noqa: E402
from claude_judge import read_meta, start_round, write_json, write_meta  # noqa: E402
from judge_report_html import AXES, build_report, collect  # noqa: E402

VERIFY = {"notices": [{"file": "가 공고", "notice_no": "1호", "why": "이름 일치", "quotes": ["<기초금액> 1원"]}],
          "answer": "검증한 답", "unverified": "확인 못 한 것"}


def _fixture(tmp_path):
    rd = tmp_path / "judge" / "round19"
    item = {"item_id": "j0001", "question": "질문", "expected_answer": "정답", "context": "근거 </script> <b>", "generated_answer": "답"}
    origin = {"run": "r1", "system": "current_default", "dataset": "new20", "id": "m1", "repeat": 1}
    start_round(rd, [item], {"j0001": origin}, batch_size=10)
    (rd / "prompt.md").write_text("채점 기준 전문", encoding="utf-8")
    write_json(rd / "results.json", {"j0001": {a: {"score": 4, "reason": f"{a} 사유"} for a in AXES}})
    write_meta(rd, {**read_meta(rd), "round": "round19", "kind": "공식", "version": "next", "graded_at": "2026-12-01T10:00:00+09:00",
                    "graded_at_source": "기록", "why": "다시 채점한 이유", "prev": "round18",
                    "changes": {"채점기": ["루브릭 v6.2 → v6.3"], "환경": [], "대상": []},
                    "grader": {"call": "격리 호출", "models": ["claude-opus-5-5"]},
                    "calls": [{"cost_usd": 1.5, "models": ["claude-opus-5-5"], "usage": {"claude-opus-5-5": {"inputTokens": 10, "outputTokens": 20}}}]})
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    raw = {"dataset": "new20", "id": "m1", "retrieved_docs": [{"source": "문서"}], "latencies": {"analyze_query": 1.0, "generate": 3.0},
           "wall_seconds": 5.0}
    (run / "current_default_raw.json").write_text(json.dumps([raw]), encoding="utf-8")
    metrics = {"source_recall_at_k": 1.0, "source_ndcg": 0.75, "chunk_recall_at_k": 0.5}
    row = {"dataset": "new20", "id": "m1", "source_hit_position": 1, "source_ndcg": 0.75, "source_recall": 1.0, "chunk_recall": 0.5}
    (run / "summary.json").write_text(json.dumps({"top_k": 5, "systems": {"current_default": {"metrics": metrics, "per_query": [row]}}}), encoding="utf-8")
    dataset = {("new20", "m1"): {"query_type": "single_doc", "ground_truth": {"sources": ["문서"]}}}
    return rd, tmp_path / "runs", dataset


def test_one_page_has_the_record_scores_cards_prompt_and_costs_last(tmp_path):
    rd, runs, dataset = _fixture(tmp_path)
    page = build_report(rd, dataset, runs)
    order = [page.index(h) for h in ("<h2>채점 기록", "<h2>점수 요약", "<h2>질문별 상세", "<h2>채점자에게 보낸 것", "<h2>시간과 비용")]
    assert order == sorted(order)
    assert "다시 채점한 이유" in page and "루브릭 v6.2 → v6.3" in page and "round18" in page and "r1 · two_stage" in page
    tail = page[page.index("<h2>시간과 비용"):]
    assert "5.00" in tail and "3.00" in tail and "$1.50" in tail  # 지연시간과 비용은 맨 밑에만
    assert "지연시간:</strong>" not in page  # 카드 안의 지연시간 줄은 빼고 맨 밑 표로 옮겼다


def test_the_grading_input_is_escaped_and_the_scores_come_from_this_grading(tmp_path):
    rd, runs, dataset = _fixture(tmp_path)
    page = build_report(rd, dataset, runs)
    assert "근거 &lt;/script&gt; &lt;b&gt;" in page and "근거 </script>" not in page and "채점 기준 전문" in page
    [group] = collect(rd, dataset, runs)
    assert group["avg"]["correctness"] == 4.0 and group["cards"][0]["memo"] == "j0001"
    assert group["metrics"]["source_ndcg"] == 0.75


def test_the_attached_verification_and_question_step_are_shown(tmp_path):
    rd, runs, dataset = _fixture(tmp_path)
    assert "원본 검증 결과" not in build_report(rd, dataset, runs)
    for folder, name, data in (("verify01", "verification.json", {"new20/m1": {"result": VERIFY}}),
                               ("asked01", "asked.json", {"new20/m1": {"question": "질문", "asked": "<설치대수>", "enough": "몇 기인지 알면 해결"}})):
        (rd.parent / folder).mkdir()
        write_json(rd.parent / folder / name, data)
    write_meta(rd, {**read_meta(rd), "attached": {"verify": "verify01", "asked": "asked01"}})
    page = build_report(rd, dataset, runs)
    assert "채점 입력: 원본 검증 결과" in page and "&lt;기초금액&gt; 1원" in page and "<기초금액>" not in page
    assert "채점 입력: 질문만 보고 정한 것" in page and "&lt;설치대수&gt;" in page and "몇 기인지 알면 해결" in page
    assert "원본 검증: verify01" in page and "질문만 보는 단계: asked01" in page


def test_without_the_run_folder_retrieval_and_latency_are_left_blank(tmp_path):
    rd, _, dataset = _fixture(tmp_path)
    page = build_report(rd, dataset, tmp_path / "nowhere")
    assert "—" in page[page.index("<h2>점수 요약"):page.index("<h2>질문별 상세")]
    assert "4.000" in page


def test_team_card_shows_chunk_recall_ndcg_and_latency_only_when_asked():
    q = {"id": "m1", "question": "q", "recall_at_k_chunk": 0.5, "ndcg": 0.75, "latencies": {"generate": 2.0},
         **{a: {"score": 5, "reason": "r"} for a in AXES}}
    card = query_card(q, 5)
    assert "<strong>Recall@K (chunk):</strong> 50%" in card and "<strong>nDCG@N (source):</strong> 0.750" in card
    assert "지연시간:" in card and "지연시간:" not in query_card(q, 5, show_latency=False)
    assert "해당 없음" in query_card({**q, "recall_at_k_chunk": None}, 5)
