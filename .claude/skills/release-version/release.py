"""버전을 확정할 때 버전이 적힌 파일을 맞추고 CHANGELOG 초안을 쓴다.

사용:
  python3 release.py <버전>           바뀔 내용만 보인다
  python3 release.py <버전> --write   파일에 쓴다
  python3 release.py <버전> --check   파일의 버전이 모두 <버전>인지 확인한다(다르면 exit 1)

고칠 파일은 VERSION_FILES에 적은 것뿐이다. CHANGELOG 초안은 이전 버전 tag 뒤의 commit 이름을 `[종류]`별로 모은 것이다.
"""
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

VERSION_FILES = ()
CHANGELOG = ""
TOML_SECTION = re.compile(r"^\[(?:project|package|tool\.poetry|workspace\.package)\][^\n]*\n(?:(?!\[).*\n?)*", re.M)
TOML_VERSION = re.compile(r"""^version\s*=\s*["']([^"']+)["']""", re.M)
PY_VERSION = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.M)


def json_span(text):
    """맨 위의 version 자리. 안쪽 객체의 version은 고르지 않는다."""
    try:
        if not isinstance(json.loads(text).get("version"), str):
            return None
    except (ValueError, AttributeError):
        return None
    for m in re.finditer(r'"version"\s*:\s*"([^"]*)"', text):
        if json.loads(text[:m.start(1)] + "?" + text[m.end(1):])["version"] == "?":
            return m.span(1)
    return None


def version_span(name, text):
    """파일에서 버전이 적힌 자리 (시작, 끝). 없으면 None."""
    if name.endswith(".json"):
        return json_span(text)
    if name.endswith(".toml"):
        for section in TOML_SECTION.finditer(text):
            if m := TOML_VERSION.search(section[0]):
                return section.start() + m.start(1), section.start() + m.end(1)
        return None
    if name.endswith(".py"):
        return m.span(1) if (m := PY_VERSION.search(text)) else None
    if Path(name).name in ("VERSION", "version.txt"):
        return m.span() if (m := re.search(r"\S+", text)) else None
    return None


def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, check=check, capture_output=True, text=True).stdout.strip()


def draft(root, version, since):
    groups = {}
    for subject in git(root, "log", "--no-merges", "--reverse", "--format=%s", f"{since}..HEAD" if since else "HEAD").splitlines():
        m = re.match(r"\[([^\]]+)\] (.+)", subject)
        groups.setdefault(m[1] if m else "기타", []).append(m[2] if m else subject)
    lines = [f"## v{version} ({date.today().isoformat()})", ""]
    for kind in sorted(groups, key=lambda k: k == "기타"):
        lines += [f"### {kind}", "", *(f"- {s}" for s in groups[kind]), ""]
    return "\n".join(lines)


def with_section(text, section):
    """가장 최근 버전의 절 위에 새 절을 넣는다."""
    if m := re.search(r"^## ", text, re.M):
        return text[:m.start()] + section + "\n" + text[m.start():]
    return (text.rstrip("\n") + "\n\n" if text.strip() else "# CHANGELOG\n\n") + section


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 or not re.fullmatch(r"\d[\w.+-]*", args[0]):
        sys.exit(__doc__)
    version, check = args[0], "--check" in sys.argv
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    changes, wrong = {}, []
    for name in VERSION_FILES:
        path = root / name
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        span = version_span(name, text)
        if span is None:
            sys.exit(f"버전이 적힌 자리를 찾지 못함: {name}(VERSION_FILES를 고친다)")
        old = text[slice(*span)]
        print(f"{name}: {old}" + (f" → {version}" if old != version and not check else ""))
        if old != version:
            wrong.append(name)
            changes[path] = text[:span[0]] + version + text[span[1]:]
    if check:
        sys.exit(f"버전이 {version}이 아닌 파일: {', '.join(wrong)}" if wrong else 0)
    if CHANGELOG:
        path = root / CHANGELOG
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if re.search(rf"^## v?{re.escape(version)}(?![\w.+-])", text, re.M):
            print(f"{CHANGELOG}: v{version} 절이 이미 있어 그대로 둔다")
        else:
            since = git(root, "describe", "--tags", "--abbrev=0", "--match", "v[0-9]*", check=False)
            section = draft(root, version, since)
            print(f"{CHANGELOG}: {since or '처음'} 뒤의 commit으로 만든 초안\n\n{section}")
            changes[path] = with_section(text, section)
    if "--write" in sys.argv:
        for path, text in changes.items():
            path.write_text(text, encoding="utf-8")
        print("씀: " + (", ".join(str(p.relative_to(root)) for p in changes) or "없음"))


if __name__ == "__main__":
    main()
