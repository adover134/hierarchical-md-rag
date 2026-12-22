"""이번 응답에서 바꾸고 commit하지 않은 파일이 있으면 응답을 끝낼 때 한 번 알린다.

- UserPromptSubmit: 그때 이미 바뀌어 있던 파일을 기록한다(사용자가 고치던 파일을 Claude의 일로 보지 않으려고).
- PostToolUse(Edit, Write): Claude가 고친 파일과 그때의 내용을 기록한다. 알림에서 Claude가 고친 파일과 아닌 파일을 나눈다.
- Stop: 기록과 달라진 파일이 있으면 응답을 끝내지 않고 Claude에게 알린다. 다시 끝내려 할 때는 통과시킨다.

commit은 하지 않는다. 기록은 `.git/commit_reminder/<session_id>.json`과 `<session_id>.edits`에 둔다.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

IN_PROGRESS = ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply")


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True, timeout=10).stdout.decode("utf-8", "surrogateescape")


def digest_of(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest() if path.is_file() else ""


def dirty(root: Path) -> dict[str, str]:
    """commit하지 않은 파일마다 내용의 hash. 지운 파일은 빈 문자열."""
    out = {}
    for entry in git(root, "status", "--porcelain=v1", "-z", "--no-renames", "-uall").split("\0"):
        if entry:
            out[entry[3:]] = digest_of(root / entry[3:])
    return out


def read_edits(log: Path) -> dict[str, str]:
    """Claude가 Edit, Write로 고친 파일마다 마지막으로 고친 뒤의 hash."""
    return dict(json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()) if log.exists() else {}


def note(path: str, digest: str, others: list[str], edits: dict[str, str]) -> str:
    if path in others:
        return " (응답을 시작할 때 이미 바뀌어 있었음: 내 변경만 넣을 수 없으면 넣지 않고 알린다)"
    if path not in edits:
        return " (Edit, Write로 고친 기록이 없음: 내 명령이 바꾼 것이 아니면 사용자가 고친 것이므로 넣지 않는다)"
    if edits[path] != digest:
        return " (내가 고친 뒤에 또 바뀜: 내 명령이 바꾼 것이 아니면 사용자의 변경이 섞였으므로 diff를 본다)"
    return ""


def message(changed: dict[str, str], others: list[str], edits: dict[str, str]) -> str:
    paths = list(changed)
    lines = [f"- {p}" + note(p, changed[p], others, edits) for p in paths[:20]]
    if len(paths) > 20:
        lines.append(f"- 그 밖에 {len(paths) - 20}개")
    return ("이번 응답에서 바뀌고 commit하지 않은 파일이 있다.\n" + "\n".join(lines)
            + "\n끝난 세부 작업이면 CLAUDE.md의 'commit과 push' 규칙대로 세부 작업별로 commit한다."
              " 덜 끝났거나, test가 실패하거나, 승인을 기다리거나, 내가 바꾼 것이 아니면 commit하지 않고 이유를 한 줄로 알린다.")


def handle(data: dict, root: Path) -> dict | None:
    git_dir = Path(git(root, "rev-parse", "--absolute-git-dir").strip())
    state = git_dir / "commit_reminder" / (re.sub(r"[^\w-]", "", data.get("session_id", "")) + ".json")
    saved = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {"open": False, "start": {}}
    log = state.with_suffix(".edits")

    if data.get("hook_event_name") == "PostToolUse":
        tool = data.get("tool_input", {})
        path = Path(os.path.realpath(root / (tool.get("file_path") or tool.get("notebook_path"))))
        top = Path(os.path.realpath(root))
        if path.is_relative_to(top):   # 동시에 도는 hook이 서로 덮지 않게 한 줄씩 덧붙인다
            state.parent.mkdir(exist_ok=True)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps([str(path.relative_to(top)), digest_of(path)]) + "\n")
        return None

    if data.get("hook_event_name") == "UserPromptSubmit":
        # 응답 도중에 온 메시지면 처음 기록을 그대로 쓴다.
        if not saved["open"]:
            state.parent.mkdir(exist_ok=True)
            start, edits = dirty(root), read_edits(log)
            # 사용자의 변경이 든 파일: 앞 응답에서 Claude가 고친 그대로인 파일은 뺀다. 한 번 섞인 파일은 commit할 때까지 남긴다.
            others = [p for p, digest in start.items() if p in saved.get("others", []) or edits.get(p) != digest]
            state.write_text(json.dumps({"open": True, "start": start, "others": others}), encoding="utf-8")
        return None

    if data.get("hook_event_name") != "Stop" or not saved["open"]:
        return None
    if data.get("background_tasks"):  # 일이 이어지므로 기록을 닫지 않는다.
        return None
    changed = {}
    if not (data.get("stop_hook_active") or data.get("permission_mode") == "plan"
            or any((git_dir / name).exists() for name in IN_PROGRESS)):
        changed = {p: digest for p, digest in dirty(root).items() if saved["start"].get(p) != digest}
    if changed:
        return {"decision": "block", "reason": message(changed, saved.get("others", list(saved["start"])), read_edits(log))}
    state.write_text(json.dumps({"open": False, "start": {}, "others": saved.get("others", [])}), encoding="utf-8")
    return None


def main() -> None:
    try:
        data = json.load(sys.stdin)
        out = handle(data, Path(os.environ.get("CLAUDE_PROJECT_DIR") or data["cwd"]))
    except Exception:  # 알림이 실패해도 작업을 막지 않는다.
        return
    if out:
        print(json.dumps(out))


if __name__ == "__main__":
    main()
