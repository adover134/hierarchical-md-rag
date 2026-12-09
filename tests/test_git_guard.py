import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "git_guard.py"
sys.path.insert(0, str(HOOK.parent))
from git_guard import check  # noqa: E402


@pytest.mark.parametrize("command", [
    "git push origin multi-agent",
    "git push --force origin main",
    "git push origin --delete release/1.2",
    "git -C /tmp/wt push origin x",
    "git -c core.pager=cat push",
    "rtk git push",
    "cd repo && git push origin multi-agent",
    "git status; git push",
    "git tag v1.4.3",
    "git tag -d v1.4.3",
    "git tag -a v1.4.3 -m msg",
    "git branch release_multi_agent/1.4.3",
    "git branch release_multi_agent/1.4.3 v1.4.3",
    "git checkout -b release_multi_agent/1.4.3",
    "git switch -c release_multi_agent/1.4.3",
    "git branch -D fix/x",
    "git branch -d fix/x",
    "git reset --hard HEAD~1",
    "git clean -fd",
    "git checkout -- .",
])
def test_asks(command):
    assert check(command)


@pytest.mark.parametrize("command", [
    "git status",
    "git log --oneline -3",
    "git tag",
    "git tag -l 'v1.*'",
    "git tag --points-at HEAD",
    "git branch",
    "git branch -a",
    "git checkout multi-agent",
    "git checkout -b feature/x",
    "git reset HEAD file.py",
    "git clean -n",
    "git diff -- .",
    "echo git push",
    "grep 'git push' README.md",
    "git commit -m 'git push later'",
])
def test_passes(command):
    assert check(command) is None


def test_hook_output_asks_with_reason():
    payload = {"tool_name": "Bash", "tool_input": {"command": "git push origin multi-agent"}}
    out = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True, text=True, check=True).stdout
    decision = json.loads(out)["hookSpecificOutput"]
    assert decision["permissionDecision"] == "ask"
    assert "git push" in decision["permissionDecisionReason"]


def test_hook_is_silent_for_other_commands():
    payload = {"tool_name": "Bash", "tool_input": {"command": "git status"}}
    out = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True, text=True, check=True).stdout
    assert out == ""
