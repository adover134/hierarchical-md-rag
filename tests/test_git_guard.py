import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "git_guard.py"
sys.path.insert(0, str(HOOK.parent))
from git_guard import RELEASE_PREFIX as P, check  # noqa: E402


@pytest.mark.parametrize("command", [
    "git push origin main",
    "git push --force origin main",
    f"git push origin --delete {P}1.2",
    "git -C /tmp/wt push origin x",
    "git -c core.pager=cat push",
    "rtk git push",
    "cd repo && git push origin main",
    "git status; git push",
    "git tag v1.4.3",
    "git tag -d v1.4.3",
    "git tag -a v1.4.3 -m msg",
    f"git branch {P}1.4.3",
    f"git branch {P}1.4.3 v1.4.3",
    f"git checkout -b {P}1.4.3",
    f"git switch -c {P}1.4.3",
    "git branch -D fix/x",
    "git branch -d fix/x",
    "git reset --hard HEAD~1",
    "git clean -fd",
    "git checkout -- .",
    "git checkout .",
    "git checkout HEAD -- .",
    "git checkout -f main",
    "git switch -f main",
    "git switch --discard-changes main",
    "git restore .",
    "git restore --source=HEAD -- :/",
    "git restore --staged --worktree .",
    "git stash drop",
    "git stash clear",
    "bash -c 'git restore .'",
    "g=git; $g restore .",
    "g=git; $g stash drop",
    # 다른 shell이나 subshell 안에 감싼 명령
    "bash -c 'git push'",
    "sh -c \"git tag v1\"",
    "bash -lc 'cd x && git push origin a'",
    "bash -c \"bash -c 'git push'\"",
    "eval git push",
    "eval 'git reset --hard'",
    "(git push)",
    "(cd x; git push)",
    "echo $(git push)",
    "nohup git push &",
    "timeout 30 git push",
    "git status & git push",
    "git branch core_release_v1.0.0",
    "git switch -c core_release_v1.0.0",
    # 풀 수 없게 감싼 명령: 이유를 모른 채로 묻는다
    "$(echo git) push",
    "`echo git` push",
    "g=git; $g push",
    "python3 -c \"import subprocess;subprocess.run(['git','push'])\"",
    "node -e \"require('child_process').execSync('git push')\"",
    # git-workflow의 내 설정 등록: Claude가 스스로 할 수 없게 묻는다
    "python3 /p/setup-release/scripts/install.py --update . --save=guard.sh --reason='이유'",
    "python3 /p/setup-release/scripts/install.py --update . --forget=guard.sh",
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
    "git checkout main",
    "git checkout -b feature/x",
    "git checkout -b fix/f",
    "git checkout -- a.txt",
    "git restore a.txt",
    "git restore --staged .",
    "git switch feature",
    "git stash",
    "git stash pop",
    "git stash list",
    "f=a.txt; git restore --staged . && echo $f",
    "b=main; git checkout $b && ls .",
    "git reset HEAD file.py",
    "git clean -n",
    "git diff -- .",
    "python3 /p/setup-release/scripts/install.py --update . --dry-run",
    "echo git push",
    "grep 'git push' README.md",
    "git commit -m 'git push later'",
    "git commit -m 'fix (a) ok'",
    "bash -c 'git status'",
    "python3 -c 'print(1)'",
    "echo $(date)",
    "git log --format='%h (%s)'",
    "echo $HOME; git status",
    "source .venv/bin/activate && pytest",
])
def test_passes(command):
    assert check(command) is None


def test_hook_output_asks_with_reason():
    payload = {"tool_name": "Bash", "tool_input": {"command": "git push origin main"}}
    out = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload),
                         capture_output=True, text=True, check=True).stdout
    decision = json.loads(out)["hookSpecificOutput"]
    assert decision["permissionDecision"] == "ask"
    assert "git push" in decision["permissionDecisionReason"]


def test_hook_is_silent_for_other_commands():
    payload = {"tool_name": "Bash", "tool_input": {"command": "git status"}}
    out = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload),
                         capture_output=True, text=True, check=True).stdout
    assert out == ""


def git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=repo,
                          capture_output=True, text=True, check=True).stdout.strip()


def ask(repo, command):
    out = subprocess.run([sys.executable, str(HOOK)], capture_output=True, text=True, check=True,
                         input=json.dumps({"tool_name": "Bash", "cwd": str(repo), "tool_input": {"command": command}})).stdout
    return json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"]


def restore_refs(repo):
    return git(repo, "for-each-ref", "--format=%(refname)", "refs/restore/").splitlines()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "저장소 a"
    root.mkdir()
    git(root, "init", "-q")
    (root / "a.txt").write_text("old")
    (root / "b.txt").write_text("old")
    (root / ".gitignore").write_text("ignored\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "init")
    return root


def change(repo):
    (repo / "a.txt").write_text("edited")
    (repo / "b.txt").write_text("staged")
    git(repo, "add", "b.txt")
    (repo / "새 파일.txt").write_text("new")
    (repo / "ignored").write_text("secret")


def test_restore_point_brings_back_discarded_files(repo):
    change(repo)
    before = git(repo, "status", "--porcelain")
    command = "git reset --hard && git clean -fd"
    reason = ask(repo, command)
    assert git(repo, "status", "--porcelain") == before  # index와 작업 폴더는 그대로
    (ref,) = restore_refs(repo)
    assert ref in reason
    assert "ignored" not in git(repo, "ls-tree", "--name-only", ref)
    subprocess.run(command, shell=True, cwd=repo, check=True, capture_output=True)
    assert not (repo / "새 파일.txt").exists()
    git(repo, "restore", f"--source={ref}", "--", ":/")
    assert [(repo / n).read_text() for n in ("a.txt", "b.txt", "새 파일.txt")] == ["edited", "staged", "new"]


@pytest.mark.parametrize("command", [
    'git -C "저장소 a" reset --hard', 'cd "저장소 a" && git checkout -- .', "bash -c 'cd \"저장소 a\"; git clean -fd'",
    'git -C "저장소 a" restore .', 'cd "저장소 a" && git checkout -f',
])
def test_restore_point_follows_folder(repo, command):
    change(repo)
    ask(repo.parent, command)
    assert len(restore_refs(repo)) == 1


@pytest.mark.parametrize("command, lost", [
    ("git stash drop", ["둘째"]), ("git stash drop 1", ["첫째"]), ("git stash drop -q stash@{1}", ["첫째"]),
    ("git stash clear", ["둘째", "첫째"]),
])
def test_dropped_stash_can_be_applied_again(repo, command, lost):
    for text in ("첫째", "둘째"):
        (repo / "a.txt").write_text(text)
        git(repo, "stash")
    reason = ask(repo, command)
    assert len(git(repo, "stash", "list").splitlines()) == 2   # 아직 지우지 않았다
    subprocess.run(command, shell=True, cwd=repo, check=True, capture_output=True)
    refs = restore_refs(repo)
    assert len(refs) == len(lost)
    for ref, text in zip(refs, lost):
        assert ref in reason
        git(repo, "stash", "apply", ref)
        assert (repo / "a.txt").read_text() == text
        git(repo, "checkout", "--", "a.txt")


def test_no_restore_point_when_nothing_is_lost(repo):
    ask(repo, "git reset --hard HEAD")
    change(repo)
    ask(repo, "git push")
    assert restore_refs(repo) == []


def test_still_asks_when_restore_point_fails(repo):
    assert "저장하지 못함" in ask(repo, "git -C $SOMEWHERE reset --hard")


def test_says_when_command_cannot_be_unwrapped(repo):
    change(repo)
    assert "저장하지 않음" in ask(repo, "g=git; $g reset --hard")


def test_warns_that_ignored_files_are_not_saved(repo):
    assert "무시하는 파일" in ask(repo, "git clean -fdx")


def test_keeps_only_recent_restore_points(repo):
    change(repo)
    for i in range(25):
        git(repo, "update-ref", f"refs/restore/20200101-0000{i:02}", "HEAD")
    ask(repo, "git reset --hard")
    refs = restore_refs(repo)
    assert len(refs) == 20 and not refs[-1].startswith("refs/restore/2020")
