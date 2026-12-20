"""release.py가 정한 파일의 버전만 바꾸고, 이전 tag 뒤의 commit으로 CHANGELOG 초안을 쓰는지 확인한다."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "release-version" / "release.py"
sys.path.insert(0, str(SCRIPT.parent))
from release import version_span  # noqa: E402


@pytest.mark.parametrize("name, text, expected", [
    ("package.json", '{"engines": {"version": "9"}, "version": "1.0.0"}', "1.0.0"),
    ("pyproject.toml", '[tool.x]\nversion = "9"\n\n[project]\nname = "a"\nversion = "1.0.0"\n', "1.0.0"),
    ("Cargo.toml", '[package]\nversion = "1.0.0"\n[dependencies]\nserde = { version = "9" }\n', "1.0.0"),
    ("src/a/__init__.py", 'x = 1\n__version__ = "1.0.0"\n', "1.0.0"),
    ("VERSION", "1.0.0\n", "1.0.0"),
    ("package.json", '{"engines": {"version": "9"}}', None),
    ("pyproject.toml", '[project]\ndynamic = ["version"]\n[tool.x]\nversion = "9"\n', None),
    ("README.md", "version: 1.0.0", None),
])
def test_finds_only_the_projects_own_version(name, text, expected):
    span = version_span(name, text)
    assert (text[slice(*span)] if span else None) == expected


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "package.json").write_text('{\n    "name": "a",\n    "version": "1.0.0"\n}\n')
    (tmp_path / "other.json").write_text('{"version": "1.0.0"}')
    git("add", ".")
    git("commit", "-qm", "[기능] 예전 것")
    git("tag", "v1.0.0")
    for subject in ("[기능] 검색", "이름 없는 것", "[오류] 깨짐", "[기능] 정렬"):
        git("commit", "-q", "--allow-empty", "-m", subject)
    text = SCRIPT.read_text(encoding="utf-8")
    text = re.sub(r"^VERSION_FILES = .*$", 'VERSION_FILES = ("package.json",)', text, flags=re.M)
    text = re.sub(r"^CHANGELOG = .*$", 'CHANGELOG = "CHANGELOG.md"', text, flags=re.M)
    (tmp_path / "release.py").write_text(text, encoding="utf-8")
    return tmp_path


def run(repo, *args):
    return subprocess.run([sys.executable, "release.py", *args], cwd=repo, capture_output=True, text=True)


def test_shows_without_writing(repo):
    out = run(repo, "1.1.0").stdout
    assert "package.json: 1.0.0 → 1.1.0" in out and "### 기능" in out
    assert "1.0.0" in (repo / "package.json").read_text() and not (repo / "CHANGELOG.md").exists()


def test_writes_version_and_changelog(repo):
    assert run(repo, "1.1.0", "--check").returncode == 1
    assert run(repo, "1.1.0", "--write").returncode == 0
    assert (repo / "package.json").read_text() == '{\n    "name": "a",\n    "version": "1.1.0"\n}\n'
    assert json.loads((repo / "other.json").read_text())["version"] == "1.0.0"
    body = (repo / "CHANGELOG.md").read_text().split("\n", 3)[3]
    assert body == "\n### 기능\n\n- 검색\n- 정렬\n\n### 오류\n\n- 깨짐\n\n### 기타\n\n- 이름 없는 것\n"
    assert run(repo, "1.1.0", "--check").returncode == 0


def test_new_section_goes_on_top_and_is_not_repeated(repo):
    (repo / "CHANGELOG.md").write_text("# CHANGELOG\n\n소개\n\n## v1.0.0 (2026-01-01)\n\n- 예전\n")
    run(repo, "1.1.0", "--write")
    text = (repo / "CHANGELOG.md").read_text()
    assert text.index("소개") < text.index("## v1.1.0") < text.index("## v1.0.0")
    run(repo, "1.1.0", "--write")
    assert (repo / "CHANGELOG.md").read_text() == text


def test_stops_when_a_listed_file_has_no_version(repo):
    (repo / "package.json").write_text('{"name": "a"}')
    out = run(repo, "1.1.0", "--write")
    assert out.returncode == 1 and "package.json" in out.stderr and not (repo / "CHANGELOG.md").exists()


def test_rejects_a_version_that_does_not_start_with_a_number(repo):
    assert run(repo, "v1.1.0", "--write").returncode == 1
