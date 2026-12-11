"""이번 응답에서 바꾸고 commit하지 않은 파일이 있으면 응답을 끝낼 때 한 번 알린다.

- UserPromptSubmit: 그때 이미 바뀌어 있던 파일을 기록한다(사용자가 고치던 파일을 Claude의 일로 보지 않으려고).
- Stop: 기록과 달라진 파일이 있으면 응답을 끝내지 않고 Claude에게 알린다. 다시 끝내려 할 때는 통과시킨다.

commit은 하지 않는다. 기록은 `.git/commit_reminder/<session_id>.json`에 둔다.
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


def dirty(root: Path) -> dict[str, str]:
    """commit하지 않은 파일마다 내용의 hash. 지운 파일은 빈 문자열."""
    out = {}
    for entry in git(root, "status", "--porcelain=v1", "-z", "--no-renames", "-uall").split("\0"):
        if entry:
            path = root / entry[3:]
            out[entry[3:]] = hashlib.sha1(path.read_bytes()).hexdigest() if path.is_file() else ""
    return out


def message(paths: list[str], start: dict[str, str]) -> str:
    lines = [f"- {p}" + (" (응답을 시작할 때 이미 바뀌어 있었음: 내 변경만 넣을 수 없으면 넣지 않고 알린다)" if p in start else "") for p in paths[:20]]
    if len(paths) > 20:
        lines.append(f"- 그 밖에 {len(paths) - 20}개")
    return ("이번 응답에서 바뀌고 commit하지 않은 파일이 있다.\n" + "\n".join(lines)
            + "\n끝난 세부 작업이면 CLAUDE.md의 'commit과 push' 규칙대로 세부 작업별로 commit한다."
              " 덜 끝났거나, test가 실패하거나, 승인을 기다리거나, 내가 바꾼 것이 아니면 commit하지 않고 이유를 한 줄로 알린다.")


def handle(data: dict, root: Path) -> dict | None:
    git_dir = Path(git(root, "rev-parse", "--absolute-git-dir").strip())
    state = git_dir / "commit_reminder" / (re.sub(r"[^\w-]", "", data.get("session_id", "")) + ".json")
    saved = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {"open": False, "start": {}}

    if data.get("hook_event_name") == "UserPromptSubmit":
        # 응답 도중에 온 메시지면 처음 기록을 그대로 쓴다.
        if not saved["open"]:
            state.parent.mkdir(exist_ok=True)
            state.write_text(json.dumps({"open": True, "start": dirty(root)}), encoding="utf-8")
        return None

    if data.get("hook_event_name") != "Stop" or not saved["open"]:
        return None
    if data.get("background_tasks"):  # 일이 이어지므로 기록을 닫지 않는다.
        return None
    changed = []
    if not (data.get("stop_hook_active") or data.get("permission_mode") == "plan"
            or any((git_dir / name).exists() for name in IN_PROGRESS)):
        changed = [p for p, digest in dirty(root).items() if saved["start"].get(p) != digest]
    if changed:
        return {"decision": "block", "reason": message(changed, saved["start"])}
    state.write_text(json.dumps({"open": False, "start": {}}), encoding="utf-8")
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
