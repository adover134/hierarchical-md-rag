"""채점 메타데이터와 버전별 색인(`scripts/judge_index.py`)의 테스트."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import judge_index  # noqa: E402


def _round(root: Path, name: str, rubric: str, run: str, graded_at: str, version: str, instruction: str = "지시") -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "prompt.md").write_text(f"루브릭 {rubric}{judge_index.PROMPT_SPLIT}{instruction}", encoding="utf-8")
    (d / "items.json").write_text(json.dumps([{"item_id": "j0001", "question": "q"}]), encoding="utf-8")
    (d / "mapping.json").write_text(json.dumps({"j0001": {"run": run, "system": "two_stage", "dataset": "new20", "id": "m1"}}), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"graded_at": graded_at, "graded_at_source": "기록", "version": version,
                                             "rubric": rubric, "attached": {}}), encoding="utf-8")
    return d


@pytest.fixture
def judge_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(judge_index, "JUDGE_DIR", tmp_path)
    monkeypatch.setattr(judge_index, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(judge_index, "HISTORY", tmp_path / "none.jsonl")
    monkeypatch.setattr(judge_index, "tag_order", lambda: ["v1.0", "v2.0", "v3.0"])
    return tmp_path


def test_diff_against_previous_official(judge_dir):
    _round(judge_dir, "round1", "v1", "runA", "2026-01-01T00:00:00+09:00", "v1.0")
    _round(judge_dir, "probe_x", "v2", "runA", "2026-01-02T00:00:00+09:00", "v1.0")
    _round(judge_dir, "round2", "v2", "runA", "2026-01-03T00:00:00+09:00", "v2.0", instruction="새 지시")
    _round(judge_dir, "round3", "v2", "runB", "2026-01-04T00:00:00+09:00", "v2.0", instruction="새 지시")
    _round(judge_dir, "round4", "v2", "runA", "2026-01-05T00:00:00+09:00", "v2.0", instruction="새 지시")
    for n in ("round1", "probe_x", "round2", "round3", "round4"):
        judge_index.record(judge_dir / n)
    meta = lambda n: json.loads((judge_dir / n / "meta.json").read_text(encoding="utf-8"))
    assert meta("round2")["prev"] == "round1"  # 시험(probe)은 직전 공식 채점이 아니다
    assert meta("round2")["changes"]["채점기"] == ["루브릭 v1 → v2", "채점 지시 변경"]
    assert meta("round3")["changes"]["환경"] == ["새로 만든 답변 runB"]
    assert meta("round4")["changes"]["환경"] == []  # 앞에서 채점한 답을 다시 채점하면 환경 변경이 아니다
    assert meta("round4")["changes"]["대상"] == ["runA: two_stage (1개)"]
    assert "prev" not in meta("probe_x")


def test_version_index_starts_from_previous_last(judge_dir):
    _round(judge_dir, "round1", "v1", "runA", "2026-01-01T00:00:00+09:00", "v1.0")
    _round(judge_dir, "round2", "v1", "runA", "2026-01-02T00:00:00+09:00", "v1.0")
    _round(judge_dir, "round3", "v2", "runA", "2026-01-03T00:00:00+09:00", "v3.0")
    for n in ("round1", "round2", "round3"):
        judge_index.record(judge_dir / n)
    judge_index.build(["v1.0", "v2.0", "v3.0"])
    v1 = (judge_dir / "index" / "v1.0.md").read_text(encoding="utf-8")
    v2 = (judge_dir / "index" / "v2.0.md").read_text(encoding="utf-8")
    v3 = (judge_dir / "index" / "v3.0.md").read_text(encoding="utf-8")
    assert "`round1`" in v1 and "`round2`" in v1 and "round3" not in v1
    assert "`round2` (초기 상태)" in v2 and "round1" not in v2  # 채점 없는 버전은 직전 버전의 마지막만
    assert "`round2` (초기 상태)" in v3 and "`round3`" in v3 and "round1" not in v3


def test_release_labels_next(judge_dir):
    _round(judge_dir, "round1", "v1", "runA", "2026-01-01T00:00:00+09:00", judge_index.NEXT)
    judge_index.record(judge_dir / "round1")
    assert judge_index.release("v1.0") == ["round1"]
    assert json.loads((judge_dir / "round1" / "meta.json").read_text(encoding="utf-8"))["version"] == "v1.0"


def test_record_keeps_manual_fields(judge_dir):
    d = _round(judge_dir, "round1", "v1", "runA", "2026-01-01T00:00:00+09:00", "v1.0")
    judge_index.record(d, why="처음")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["changes_manual"]["환경"] = ["DB 다시 만듦"]
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    again = judge_index.record(d)
    assert again["why"] == "처음" and again["changes_manual"]["환경"] == ["DB 다시 만듦"]
    assert again["graded_at"] == "2026-01-01T00:00:00+09:00"


def test_prune_keeps_baseline_current_and_what_they_use(judge_dir):
    _round(judge_dir, "round1", "v1", "runA", "2026-01-01T00:00:00+09:00", "v1.0")
    _round(judge_dir, "round2", "v1", "runA", "2026-01-02T00:00:00+09:00", "v1.0")
    _round(judge_dir, "round3", "v2", "runA", "2026-01-03T00:00:00+09:00", "v2.0")
    _round(judge_dir, "round4", "v2", "runA", "2026-01-04T00:00:00+09:00", judge_index.NEXT)
    (judge_dir / "keep.json").write_text(json.dumps({"round1": "시험 원본"}, ensure_ascii=False), encoding="utf-8")
    for n in ("round1", "round2", "round3", "round4"):
        judge_index.record(judge_dir / n)
    judge_index.build(["v1.0", "v2.0"])
    assert judge_index.prune() == ["round2"]
    assert sorted(p.name for p in (judge_dir / "index").glob("*.md")) == ["README.md", "next.md"]
    nxt = (judge_dir / "index" / "next.md").read_text(encoding="utf-8")
    assert "`round3` (초기 상태)" in nxt and "`round4`" in nxt
    assert "`round1`: 시험 원본" in (judge_dir / "index" / "README.md").read_text(encoding="utf-8")


def test_unfinished_folders_are_not_indexed_and_the_index_links_the_record(judge_dir):
    d = _round(judge_dir, "round1", "v1", "runA", "2026-01-01T00:00:00+09:00", judge_index.NEXT)
    judge_index.record(d)
    (d / "report.html").write_text("<html></html>", encoding="utf-8")
    (judge_dir / "round2").mkdir()
    (judge_dir / "round2" / "meta.json").write_text(json.dumps({"rubric": "v1", "attached": {}}), encoding="utf-8")
    judge_index.build()
    nxt = (judge_dir / "index" / "next.md").read_text(encoding="utf-8")
    assert "[채점 기록](../round1/report.html)" in nxt and "round2" not in nxt
