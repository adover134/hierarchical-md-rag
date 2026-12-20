import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "commit_reminder.py"


class Repo:
    def __init__(self, root):
        self.root = root
        self.git("init", "-q")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        self.write("a.txt", "처음")
        self.commit()

    def git(self, *args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=self.root, check=True, capture_output=True)

    def write(self, name, text):
        (self.root / name).write_text(text, encoding="utf-8")

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-q", "-m", "x")

    def hook(self, event, **extra):
        out = subprocess.run(
            [sys.executable, str(HOOK)], capture_output=True, text=True, check=True,
            input=json.dumps({"hook_event_name": event, "session_id": "s1", "cwd": str(self.root), **extra}),
            env={**os.environ, "CLAUDE_PROJECT_DIR": str(self.root)}).stdout
        return json.loads(out)["reason"] if out else None

    def prompt(self):
        assert self.hook("UserPromptSubmit") is None

    def edit(self, name, text):
        """Claude가 Edit, Write로 고친 것을 흉내 낸다."""
        self.write(name, text)
        assert self.hook("PostToolUse", tool_name="Write", tool_input={"file_path": str(self.root / name)}) is None

    def stop(self, **extra):
        return self.hook("Stop", **extra)


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def test_names_the_files_changed_in_this_turn(repo):
    repo.prompt()
    repo.write("a.txt", "바뀜")
    repo.write("한글 이름.txt", "새 파일")
    reason = repo.stop()
    assert "- a.txt" in reason and "- 한글 이름.txt" in reason


def test_reminds_once_per_turn(repo):
    repo.prompt()
    repo.write("a.txt", "바뀜")
    assert repo.stop()
    assert repo.stop(stop_hook_active=True) is None


def test_silent_after_commit(repo):
    repo.prompt()
    repo.write("a.txt", "바뀜")
    repo.commit()
    assert repo.stop() is None


def test_silent_when_only_the_user_had_changes(repo):
    repo.write("a.txt", "사용자가 고치던 것")
    repo.prompt()
    assert repo.stop() is None


def test_marks_a_file_that_was_already_changed(repo):
    repo.write("a.txt", "사용자가 고치던 것")
    repo.prompt()
    repo.write("a.txt", "Claude도 고침")
    assert "이미 바뀌어 있었음" in repo.stop()


def test_a_message_during_the_turn_keeps_the_first_record(repo):
    repo.prompt()
    repo.write("a.txt", "바뀜")
    repo.prompt()
    assert "- a.txt" in repo.stop()


def test_left_over_files_are_not_repeated_in_a_question_turn(repo):
    repo.prompt()
    repo.write("a.txt", "승인을 기다림")
    assert repo.stop()
    assert repo.stop(stop_hook_active=True) is None
    repo.prompt()
    assert repo.stop() is None


def line_of(reason, name):
    return next(x for x in reason.splitlines() if x.startswith(f"- {name}"))


def test_tells_claude_edits_from_the_rest(repo):
    repo.prompt()
    repo.edit("한글.txt", "Claude가 씀")
    repo.write("b.txt", "응답 도중에 사용자나 명령이 씀")
    repo.edit("c.txt", "Claude가 씀")
    repo.write("c.txt", "그 뒤에 또 바뀜")
    reason = repo.stop()
    assert line_of(reason, "한글.txt") == "- 한글.txt"
    assert "고친 기록이 없음" in line_of(reason, "b.txt")
    assert "또 바뀜" in line_of(reason, "c.txt")


def test_my_left_over_file_is_still_mine_in_the_next_turn(repo):
    repo.prompt()
    repo.edit("a.txt", "승인을 기다림")
    assert repo.stop() and repo.stop(stop_hook_active=True) is None
    repo.prompt()
    repo.edit("a.txt", "이어서 고침")
    assert line_of(repo.stop(), "a.txt") == "- a.txt"


def test_a_mixed_file_stays_mixed_until_commit(repo):
    repo.write("a.txt", "사용자가 고치던 것")
    for text in ("Claude도 고침", "또 고침"):
        repo.prompt()
        repo.edit("a.txt", text)
        assert "이미 바뀌어 있었음" in repo.stop()
        assert repo.stop(stop_hook_active=True) is None
    repo.commit()
    repo.prompt()
    repo.edit("a.txt", "새로 고침")
    assert line_of(repo.stop(), "a.txt") == "- a.txt"


def test_edits_outside_the_repo_are_ignored(repo, tmp_path_factory):
    repo.prompt()
    repo.hook("PostToolUse", tool_name="Write", tool_input={"file_path": str(tmp_path_factory.mktemp("x") / "a.txt")})
    assert repo.stop() is None


def test_deleted_file_counts(repo):
    repo.prompt()
    (repo.root / "a.txt").unlink()
    assert "- a.txt" in repo.stop()


def test_waits_for_background_work(repo):
    repo.prompt()
    repo.write("a.txt", "바뀜")
    assert repo.stop(background_tasks=[{"id": "1"}]) is None
    repo.prompt()
    assert "- a.txt" in repo.stop()


def test_silent_in_plan_mode_and_during_a_merge(repo):
    repo.prompt()
    repo.write("a.txt", "바뀜")
    assert repo.stop(permission_mode="plan") is None
    repo.prompt()
    repo.write("a.txt", "또 바뀜")
    (repo.root / ".git" / "MERGE_HEAD").write_text("x")
    assert repo.stop() is None


def test_silent_without_a_record_and_outside_git(repo, tmp_path_factory):
    repo.write("a.txt", "바뀜")
    assert repo.stop() is None
    repo.root = tmp_path_factory.mktemp("plain")
    assert repo.stop() is None
