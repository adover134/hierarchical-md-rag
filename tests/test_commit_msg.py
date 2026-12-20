import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".githooks" / "commit-msg"
KINDS = runpy.run_path(str(HOOK), run_name="commit_msg")["KINDS"]


def run(tmp_path, message):
    f = tmp_path / "COMMIT_EDITMSG"
    f.write_text(message, encoding="utf-8")
    return subprocess.run([sys.executable, str(HOOK), str(f)], capture_output=True, text=True,
                          env={**os.environ, "GIT_EDITOR": ":"})


@pytest.mark.parametrize("kind", KINDS)
def test_accepts_every_kind(tmp_path, kind):
    assert run(tmp_path, f"[{kind}] 내용").returncode == 0
    assert run(tmp_path, f"[{kind}] 내용\n\n본문").returncode == 0


@pytest.mark.parametrize("message", [
    "Merge branch 'x'",
    f'Revert "[{KINDS[0]}] 내용"',
    f"fixup! [{KINDS[0]}] 내용",
])
def test_accepts_messages_made_by_git(tmp_path, message):
    assert run(tmp_path, message).returncode == 0


@pytest.mark.parametrize("message", [
    "",
    "내용만 있는 이름",
    "docs: 내용",
    "[docs] 내용",
    f"# 주석\n\n[{KINDS[0]}] 본문에만 있는 종류",
    "[목록에없는종류] 내용",
    f"[{KINDS[0]}]내용",
    f"[{KINDS[0]}] ",
    f"내용 [{KINDS[0]}] 내용",
    f"내용\n\n[{KINDS[0]}] 본문에만 있는 종류",
])
def test_rejects_with_the_list_of_kinds(tmp_path, message):
    result = run(tmp_path, message)
    assert result.returncode == 1
    assert all(kind in result.stderr for kind in KINDS)


def test_skips_comments_only_when_an_editor_was_used(tmp_path):
    def commit(*args, editor):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", f"core.hooksPath={HOOK.parent}",
                               "-c", f"core.editor={editor}", "commit", "--allow-empty", *args], cwd=tmp_path, env=env, capture_output=True)

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    script = tmp_path / "editor.sh"
    script.write_text(f"#!/bin/sh\nprintf '# 설명\\n[{KINDS[0]}] 내용\\n' > \"$1\"\n", encoding="utf-8")
    script.chmod(0o755)
    assert commit("-m", "# 설명", "-m", f"[{KINDS[0]}] 내용", editor="true").returncode == 1
    assert commit(editor=script).returncode == 0
