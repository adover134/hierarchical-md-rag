"""Claude 채점 파이프라인(`scripts/claude_judge.py`)의 배치 내보내기와 결과 검증 테스트."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from claude_judge import AXES, build_items, read_json, shortcut_metadata, split_batches, start_round, validate_results  # noqa: E402


def _rec(i, answer="답", error=None):
    r = {"dataset": "new20", "id": f"m{i}", "repeat": 1, "answer": answer, "evidence": f"근거{i}",
         "retrieved_docs": [{"content": f"청크{i}-{j}"} for j in range(7)]}
    if error:
        r["error"] = error
    return r


ITEMS = {("new20", f"m{i}"): {"question": f"질문{i}", "expected_answer": f"정답{i}"} for i in range(1, 6)}


class TestBuildItems:
    def test_context_is_evidence_plus_top_k_chunks_each_with_the_metadata_header(self):
        rec = _rec(1)
        for j, doc in enumerate(rec["retrieved_docs"]):
            doc.update(chunk_id=f"h_{j}", page=j + 1)
        chunks = {f"h_{j}": {"source": f"문서{j}", "org": "공고명", "project_name": "기관명"} for j in range(7)}
        items, _ = build_items({("run", "sys"): [rec]}, ITEMS, k=5, seed=1, chunks=chunks)
        assert items[0]["context"] == "근거1\n\n" + "\n\n".join(
            f"[공고명 - 문서{j} p.{j + 1}] | project=기관명\n청크1-{j}" for j in range(5))

    def test_a_shortcut_row_takes_its_header_from_the_notice_list(self, tmp_path):
        listing = tmp_path / "metadata.csv"
        listing.write_text("파일명,공고명,공고기관\n가 공사.md,가 공사,가 기관\n", encoding="utf-8-sig")
        rec = _rec(1)
        rec["retrieved_docs"] = [{"source": "가 공사.md", "content": "사업비: 1원", "chunk_id": None, "page": None}]
        items, _ = build_items({("r", "s"): [rec]}, ITEMS, k=5, seed=1, rows=shortcut_metadata(listing))
        assert items[0]["context"] == "근거1\n\n[가 공사 - 가 공사.md] | project=가 기관\n사업비: 1원"

    def test_item_ids_are_blind_and_mapping_keeps_the_origin(self):
        items, mapping = build_items({("dbcmp3", "A"): [_rec(1)], ("dbcmp4", "B"): [_rec(1)]}, ITEMS, k=5, seed=1)
        assert all(set(i) == {"item_id", "question", "expected_answer", "context", "generated_answer"} for i in items)
        assert {m["run"] for m in mapping.values()} == {"dbcmp3", "dbcmp4"}
        assert set(mapping) == {i["item_id"] for i in items}

    def test_identical_answers_stay_separate_items(self):
        items, _ = build_items({("r", "A"): [_rec(1)], ("r", "B"): [_rec(1)]}, ITEMS, k=5, seed=1)
        assert len(items) == 2

    def test_shuffle_is_deterministic_for_a_seed(self):
        recs = {("r", "s"): [_rec(i) for i in range(1, 6)]}
        a, _ = build_items(recs, ITEMS, k=5, seed=7)
        b, _ = build_items(recs, ITEMS, k=5, seed=7)
        assert [i["question"] for i in a] == [i["question"] for i in b]

    def test_errored_records_are_skipped(self):
        items, _ = build_items({("r", "s"): [_rec(1), _rec(2, error="x")]}, ITEMS, k=5, seed=1)
        assert len(items) == 1


def test_split_batches_sizes():
    assert [len(b) for b in split_batches(list(range(25)), 10)] == [10, 10, 5]


def _ok():
    return {a: {"score": 4, "reason": "근거"} for a in AXES}


class TestValidateResults:
    def test_complete_valid_results_pass(self):
        assert validate_results({"j1": _ok()}, ["j1"]) == []

    def test_missing_items_are_reported(self):
        assert any("j2" in p for p in validate_results({"j1": _ok()}, ["j1", "j2"]))

    def test_score_must_be_an_integer_between_0_and_5(self):
        bad = _ok(); bad["correctness"]["score"] = 7
        assert any("correctness" in p for p in validate_results({"j1": bad}, ["j1"]))
        bad2 = _ok(); bad2["faithfulness"]["score"] = 3.5
        assert any("faithfulness" in p for p in validate_results({"j1": bad2}, ["j1"]))

    def test_missing_axis_is_reported(self):
        bad = _ok(); del bad["context_relevance"]
        assert any("context_relevance" in p for p in validate_results({"j1": bad}, ["j1"]))

    def test_unknown_items_are_reported(self):
        assert any("j9" in p for p in validate_results({"j1": _ok(), "j9": _ok()}, ["j1"]))


# --- 채점 기준: 팀 rubric + 추가 기준 4개 -------------------------------------------------------------

def test_rubric_is_the_team_prompt_followed_only_by_the_five_approved_criteria():
    from claude_judge import rubric_text
    from src.evaluation.llm_judge import JUDGE_SYSTEM_PROMPT

    assert rubric_text() == JUDGE_SYSTEM_PROMPT + """

## 추가 기준
1. 항목의 "질문이 묻는 정보"와 "질문이 해결되는 조건"은 질문만 보고 먼저 정한 것이다. 위 채점 기준의 "핵심 정보", "핵심 포인트", "주요 정보"는 이것을 뜻한다.
   생성 답변이 그 조건을 사실대로 채우면 Correctness와 Answer coverage는 5점이다.
   기대 답변, context, 검증 결과는 값이 맞는지 확인하는 데 쓴다. 그 안의 다른 내용, 구분, 표현, 형식이 답에 없다고 깎지 않는다. 조건을 채운 답에서 값을 합치거나 줄여 말해 원문의 구분이 보이지 않는 것도 감점 사유가 아니다.
   괄호 안의 값이 빠지거나 달라도 Correctness를 깎지 않는다.
   context의 값에서 바로 계산해 알려준 것은 context에서 직접 확인되는 것으로 본다. 서로 다른 항목의 값을 더한 것도 추론이나 해석으로 감점하지 않는다.
2. 비교 질문의 답은 비교 결과다. 비교의 근거가 된 값이 답변에 없어도
   Correctness와 Answer coverage를 깎지 않는다.
3. 질문이 묻는 금액의 이름과 답변이나 context가 쓴 이름이 달라도(예: 기초금액을 사업비로)
   값이 같으면 Correctness, Answer coverage, Context relevance를 깎지 않는다.
4. 질문에 적힌 사업 이름과 context의 공고명이나 문서 이름이 달라도, 그것만으로 다른 문서나 다른 사업이라고
   판단하지 않는다. 답변이 문서나 context의 공고명, 기관명을 쓴 것도 감점하지 않는다.
   공고명 말고도 다른 문서임을 보여 주는 내용(질문과 다른 기관, 질문과 무관한 본문)이 있으면 그 내용으로 판단한다.
   이 기준은 네 축 모두에 적용한다.
5. Context relevance는 기대 답변에서 context 방향으로 판단한다.
   질문의 공고(검증 결과의 공고)에서 온 context에 핵심 정보의 값이 있으면 5점이고,
   함께 있는 다른 내용은 깎지 않는다. 확인되지 않는 정도에 따라 깎는다.
   다른 공고의 context는 값이 같아도 인정하지 않는다.
"""


def test_grader_input_follows_the_attach_order_and_copies_nothing(tmp_path):
    import json as _json

    import claude_judge as cj

    rd = tmp_path / "round1"
    items = [{"item_id": f"j{n}", "question": f"질문 {n}"} for n in (1, 2, 3)]
    mapping = {f"j{n}": {"run": "r", "system": "s", "dataset": "new20", "id": f"m{n}", "repeat": 1} for n in (1, 2, 3)}
    cj.start_round(rd, items, mapping, batch_size=2)
    for folder, name, data in (("asked01", "asked.json", {f"new20/m{n}": {"question": f"질문 {n}", "asked": "a", "enough": "e"} for n in (1, 2, 3)}),
                               ("verify01", "verification.json", {f"new20/m{n}": {"result": {"answer": str(n)}} for n in (1, 2, 3)})):
        (tmp_path / folder).mkdir()
        cj.write_json(tmp_path / folder / name, data)
    cj.attach_source(rd, "asked", tmp_path / "asked01" / "asked.json")
    cj.attach_source(rd, "verify", tmp_path / "verify01" / "verification.json")
    batches = cj.grader_batches(rd)
    assert [name for name, _ in batches] == ["batch_01", "batch_02"]
    first = _json.loads(batches[0][1])[0]
    assert list(first) == ["item_id", "question", cj.ASKED_KEY, cj.ENOUGH_KEY, cj.VERIFY_KEY]
    assert batches[0][1] == _json.dumps(_json.loads(batches[0][1]), ensure_ascii=False, indent=1)
    assert sorted(p.name for p in rd.iterdir()) == ["items.json", "mapping.json", "meta.json", "prompt.md"]


def test_grading_files_hide_contacts_and_keep_everything_else(tmp_path):
    context = ("문의: hong.gd@example.co.kr, 재무과(☏043-740-1234)\n02)732-1234, (043) 740-1234, 010-1234-5678 "
               "공고 R26BK01672953-000, 2026-02-1200, 금액 1,200,345,000원, 2026. 02. 1200-3000, (02-01) 2026-1200")
    start_round(tmp_path, [{"item_id": "j0001", "context": context}], {"j0001": {"id": "m1"}}, 10)
    assert read_json(tmp_path / "items.json")[0]["context"] == (
        "문의: ***@example.co.kr, 재무과(☏043-***-****)\n02)***-****, (043) ***-****, 010-***-**** "
        "공고 R26BK01672953-000, 2026-02-1200, 금액 1,200,345,000원, 2026. 02. 1200-3000, (02-01) 2026-1200")
