"""PreToolUse hook: 원격에 나가거나 되돌리기 어려운 git 명령은 실행 전에 사용자에게 묻는다.

막지 않고 묻기만 한다(permissionDecision "ask"). 명령을 `&&`, `||`, `;`, `|`, `&`, 줄바꿈,
`( )`, `$( )`, backtick 단위로 나눠 각각 검사하고, `git -C 경로`, `git -c 키=값`, `rtk git …`처럼
앞에 붙는 것도 git 명령으로 본다. `bash -c '…'`, `sh -c`, `eval …` 안의 명령도 풀어서 검사한다.
풀 수 없게 감싼 명령(`$(echo git) push`, `g=git; $g push`, `python -c` 등)에 git과 위험한 단어가 함께 있으면
이유를 모른 채로 묻는다. script 파일(`bash deploy.sh`) 안의 명령은 보지 못한다.

변경을 버리는 명령(`reset --hard`, `clean -f`, `checkout .`, `checkout -f`, `restore .`, `switch -f`)이면 묻기 전에
지금 파일을 `refs/restore/<시각>`에 저장한다. `stash drop`, `stash clear`면 지울 stash를 저장한다. 파일 하나를 되돌리는
명령(`restore a.txt`)은 묻지 않는다. index와 작업 폴더는 바꾸지 않는다. `.gitignore`가 무시하는 파일은 저장하지 않는다.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

RELEASE_PREFIX = "release_multi_agent/"
GLOBAL_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}
RESTORE_REFS = "refs/restore/"
RESTORE_KEEP = 20
TAG_READ_ONLY = {"-l", "--list", "--points-at", "--contains", "--no-contains", "--merged", "--no-merged", "-n", "--column", "--sort"}

CHECKOUT_ALL = "git checkout .: 폴더 전체의 변경을 버림"
RESTORE_ALL = "git restore .: 폴더 전체의 변경을 버림"
FORCE_SWITCH = "git checkout -f, switch -f: 변경을 버리고 옮김"
RESET_HARD = "git reset --hard: 변경을 버림"
CLEAN = "git clean -f: 추적하지 않는 파일을 지움"
STASH = "git stash drop, clear: 치워 둔 변경을 지움"
DISCARDS = (CHECKOUT_ALL, RESTORE_ALL, FORCE_SWITCH, RESET_HARD, CLEAN, STASH)
WHOLE = {".", "./", "*", ":/", ":/."}   # 폴더 전체를 가리키는 경로
FORCE = re.compile(r"-[a-zA-Z]*f[a-zA-Z]*|--force")

SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
PREFIXES = ("rtk", "sudo", "env", "command", "nohup", "time", "exec", "nice", "xargs")
INDIRECT = re.compile(r"\$\(|`|\$\{?[A-Za-z_]\w*|\beval\b|\b(?:ba|z|da|k)?sh\b[^;&|]*\s-\w*c\b|\b(?:python3?|node|perl|ruby)\b[^;&|]*\s-[ce]\b|\bsource\b|(?:^|\s)\.\s")
DISCARD_WORD = re.compile(r"\breset\b.*--hard|\bclean\b.*\s-\w*f|\bstash\s+(?:drop|clear)\b"
                          r"|\b(?:checkout|switch)\s[^;&|\n]*(?:\s-f\b|--force\b|--discard-changes\b)"
                          r"|\b(?:checkout|restore)\s(?![^;&|\n]*--staged)(?:[^;&|\n]*\s)?(?:\.|:/)(?=[\s'\";)]|$)", re.S)
RISKY_WORD = re.compile(r"\b(?:push|tag|reset|clean)\b|branch\s+-[dD]|" + re.escape(RELEASE_PREFIX) + "|" + DISCARD_WORD.pattern, re.S)


def segments(command: str) -> list[list[str]]:
    out = []
    for part in re.split(r"&&|\|\||\$\(|[;|&\n()`]", command):
        try:
            words = shlex.split(part)
        except ValueError:
            words = part.split()
        if words:
            out.append(words)
    return out


def git_args(words: list[str]) -> list[str] | None:
    i = 0
    while i < len(words) and (re.fullmatch(r"\w+=\S*", words[i]) or words[i] in PREFIXES or words[i] == "timeout"):
        i += 2 if words[i] == "timeout" else 1
    if i >= len(words) or words[i].rsplit("/", 1)[-1] != "git":
        return None
    i += 1
    while i < len(words) and words[i].startswith("-"):
        i += 2 if words[i] in GLOBAL_WITH_VALUE else 1
    return words[i:]


def reason(args: list[str]) -> str | None:
    if not args:
        return None
    sub, rest = args[0], args[1:]
    if sub == "push":
        return "git push: 원격에 나가는 변경"
    if sub == "tag":
        if not rest or any(a in TAG_READ_ONLY or a.startswith(("--list", "--points-at", "--sort", "--contains", "-n")) for a in rest):
            return None
        return "git tag: 버전 표시를 만들거나 지움"
    if sub == "branch":
        if any(a in ("-d", "-D", "--delete") for a in rest):
            return "git branch 삭제"
        if any(a.startswith(RELEASE_PREFIX) for a in rest if not a.startswith("-")):
            return "release branch 생성"
        return None
    if sub in ("checkout", "switch"):
        if any(a in ("-b", "-B", "-c", "-C") for a in rest) and any(a.startswith(RELEASE_PREFIX) for a in rest):
            return "release branch 생성"
        options = rest[:rest.index("--")] if "--" in rest else rest
        if any(FORCE.fullmatch(a) or a == "--discard-changes" for a in options):
            return FORCE_SWITCH
        return CHECKOUT_ALL if sub == "checkout" and WHOLE & set(rest) else None
    if sub == "restore":
        staged_only = any(a in ("-S", "--staged") for a in rest) and not any(a in ("-W", "--worktree", "-SW", "-WS") for a in rest)
        return RESTORE_ALL if WHOLE & set(rest) and not staged_only else None
    if sub == "stash" and rest[:1] in (["drop"], ["clear"]):
        return STASH
    if sub == "reset" and "--hard" in rest:
        return RESET_HARD
    if sub == "clean" and any(FORCE.fullmatch(a) for a in rest):
        return CLEAN
    return None


def inner(words: list[str]) -> str | None:
    """`bash -c '…'`, `sh -lc '…'`, `eval …`이면 그 안의 명령 문자열."""
    i = 0
    while i < len(words) and (re.fullmatch(r"\w+=\S*", words[i]) or words[i] in PREFIXES):
        i += 1
    if i >= len(words):
        return None
    name = words[i].rsplit("/", 1)[-1]
    if name == "eval":
        return " ".join(words[i + 1:])
    if name in SHELLS:
        for j in range(i + 1, len(words) - 1):
            if re.fullmatch(r"-\w*c\w*", words[j]):
                return words[j + 1]
    return None


def found_reasons(command: str, depth: int = 0) -> list[str]:
    found = []
    for words in segments(command):
        if (args := git_args(words)) is not None and (r := reason(args)):
            found.append(r)
        elif depth < 5 and (sub := inner(words)) is not None:
            found += found_reasons(sub, depth + 1)
    return found


def check(command: str) -> str | None:
    found = found_reasons(command)
    if not found and INDIRECT.search(command) and re.search(r"\bgit\b", command) and RISKY_WORD.search(command):
        found = ["감싼 명령 안에 위험할 수 있는 git 명령이 있음(풀어서 확인하지 못함)"]
    return "; ".join(dict.fromkeys(found)) or None


def quoted_segments(command: str) -> list[list[str]]:
    """segments와 같지만 따옴표 안에서는 나누지 않는다(`bash -c 'cd x; git clean -fd'`)."""
    lex = shlex.shlex(command, posix=True, punctuation_chars=";&|()\n")
    lex.whitespace, lex.commenters, lex.whitespace_split = " \t\r", "", True
    try:
        tokens = list(lex)
    except ValueError:
        return segments(command)
    out = [[]]
    for token in tokens:
        if set(token) <= set(";&|()\n"):
            out.append([])
        else:
            out[-1].append(token)
    return [words for words in out if words]


def discards(command: str, cwd: str, depth: int = 0) -> list[tuple[str, str | None]]:
    """변경을 버리는 git 명령마다 (돌 폴더, 지울 stash). stash 명령이 아니면 지울 stash는 None이다. 앞의 `cd`와 `git -C`를 따라간다."""
    out = []
    for words in quoted_segments(command):
        if words[0] == "cd" and len(words) > 1:
            cwd = os.path.join(cwd, os.path.expanduser(words[1]))
        elif (args := git_args(words)) is not None:
            if (why := reason(args)) in DISCARDS:
                before = words[:len(words) - len(args)]
                folder = os.path.join(cwd, *(b for a, b in zip(before, before[1:]) if a == "-C"))
                which = next((a for a in args[2:] if not a.startswith("-")), "0") if args[1:2] == ["drop"] else "all"
                out.append((folder, which if why == STASH else None))
        elif depth < 5 and (sub := inner(words)) is not None:
            out += discards(sub, cwd, depth + 1)
    return list(dict.fromkeys(out))


def save_stashes(folder: str, which: str) -> list[str]:
    """지울 stash를 ref로 저장하고 그 이름들을 돌려준다. which는 stash의 번호나 이름, 모두면 "all"."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True, text=True, timeout=60).stdout.split()

    name = f"stash@{{{which}}}" if which.isdigit() else which
    commits = git("stash", "list", "--format=%H") if which == "all" else git("rev-parse", "--verify", name)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    refs = [f"{RESTORE_REFS}{stamp}-stash-{i}" for i in range(len(commits))]
    for ref, commit in zip(refs, commits):
        git("update-ref", ref, commit)
    return refs


def save_restore_point(folder: str) -> str | None:
    """commit하지 않은 변경과 추적하지 않는 파일을 ref로 저장하고 그 이름을 돌려준다. 버릴 변경이 없으면 None."""
    who = {f"GIT_{role}_{key}": value for role in ("AUTHOR", "COMMITTER")
           for key, value in (("NAME", "git_guard"), ("EMAIL", "git_guard@localhost"))}

    def git(*args, cwd=folder, env=None, check=True):
        return subprocess.run(["git", *args], cwd=cwd, env={**os.environ, **who, **(env or {})}, check=check,
                              capture_output=True, text=True, errors="replace", timeout=60).stdout.strip()

    top = git("rev-parse", "--show-toplevel")
    index = Path(git("rev-parse", "--path-format=absolute", "--git-path", "index"))
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
        if index.exists():
            shutil.copy(index, env["GIT_INDEX_FILE"])
        git("add", "-A", "--sparse", ".", cwd=top, env=env)
        tree = git("write-tree", env=env)
    head = git("rev-parse", "-q", "--verify", "HEAD", check=False)
    if head and tree == git("rev-parse", "HEAD^{tree}"):
        return None
    ref = RESTORE_REFS + datetime.now().strftime("%Y%m%d-%H%M%S")
    git("update-ref", ref, git("commit-tree", tree, *(["-p", head] if head else []), "-m", "restore point"))
    for old in git("for-each-ref", "--sort=-refname", "--format=%(refname)", RESTORE_REFS).splitlines()[RESTORE_KEEP:]:
        git("update-ref", "-d", old)
    return ref


def restore_notes(command: str, cwd: str) -> list[str]:
    notes = []
    found = discards(command, cwd)
    if not found and DISCARD_WORD.search(command):
        notes.append("🔴 명령을 풀지 못해 복구 지점을 저장하지 않음")
    for folder, stash in found:
        try:
            if stash is not None:
                notes += [f"지울 stash를 {ref}에 저장함(되돌리기: git stash apply {ref})" for ref in save_stashes(folder, stash)]
            elif ref := save_restore_point(folder):
                notes.append(f"지금 파일을 {ref}에 저장함(되돌리기: git restore --source={ref} -- :/)")
        except (OSError, subprocess.SubprocessError):
            notes.append(f"🔴 복구 지점을 저장하지 못함: {folder}")
    if re.search(r"\bclean\b[^;&|\n]*\s-\w*[xX]", command):
        notes.append("🔴 .gitignore가 무시하는 파일(.env 등)은 저장하지 않음")
    return notes


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        return
    if data.get("tool_name") != "Bash":
        return
    command = (data.get("tool_input") or {}).get("command", "")
    why = check(command)
    if why:
        notes = restore_notes(command, data.get("cwd") or os.getcwd())
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": ". ".join([f"확인 필요: {why}", *notes]),
            **({"additionalContext": ". ".join(notes)} if notes else {}),
        }}, ensure_ascii=False))


if __name__ == "__main__":
    main()
