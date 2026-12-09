"""PreToolUse hook: 원격에 나가거나 되돌리기 어려운 git 명령은 실행 전에 사용자에게 묻는다.

막지 않고 묻기만 한다(permissionDecision "ask"). 명령을 `&&`, `||`, `;`, `|`, 줄바꿈 단위로 나눠
각각 검사하고, `git -C 경로`, `git -c 키=값`, `rtk git …`처럼 앞에 붙는 것도 git 명령으로 본다.
"""
import json
import re
import shlex
import sys

RELEASE_PREFIX = "release_multi_agent/"
GLOBAL_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}
TAG_READ_ONLY = {"-l", "--list", "--points-at", "--contains", "--no-contains", "--merged", "--no-merged", "-n", "--column", "--sort"}


def segments(command: str) -> list[list[str]]:
    out = []
    for part in re.split(r"&&|\|\||[;|\n]", command):
        try:
            words = shlex.split(part)
        except ValueError:
            words = part.split()
        if words:
            out.append(words)
    return out


def git_args(words: list[str]) -> list[str] | None:
    """git 명령이면 전역 옵션 뒤의 인자(subcommand부터)를, 아니면 None."""
    i = 0
    while i < len(words) and (re.fullmatch(r"\w+=\S*", words[i]) or words[i] in ("rtk", "sudo", "env", "command")):
        i += 1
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
        if sub == "checkout" and "--" in rest and rest[rest.index("--") + 1:] in (["."], ["*"]):
            return "git checkout -- .: 작업 폴더의 변경을 버림"
        return None
    if sub == "reset" and "--hard" in rest:
        return "git reset --hard: 변경을 버림"
    if sub == "clean" and any(re.fullmatch(r"-\w*f\w*|--force", a) for a in rest):
        return "git clean -f: 추적하지 않는 파일을 지움"
    return None


def check(command: str) -> str | None:
    found = [r for words in segments(command) if (args := git_args(words)) is not None and (r := reason(args))]
    return "; ".join(dict.fromkeys(found)) or None


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        return
    if data.get("tool_name") != "Bash":
        return
    why = check((data.get("tool_input") or {}).get("command", ""))
    if why:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": f"확인 필요: {why}",
        }}, ensure_ascii=False))


if __name__ == "__main__":
    main()
