import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".githooks" / "commit-msg"


def run(tmp_path, message):
    f = tmp_path / "COMMIT_EDITMSG"
    f.write_text(message, encoding="utf-8")
    return subprocess.run([sys.executable, str(HOOK), str(f)], capture_output=True, text=True)


@pytest.mark.parametrize("message", [
    "[채점결과] round30 공식 채점",
    "[채점변경] 루브릭 v6.4\n\n본문",
    "[채점오류] 빠진 결과 추가",
    "[기능] 목록 답변",
    "[오류] 지연 시간 기록",
    "[문서] 08 갱신",
    "[설정] hook 추가",
    "[버전] 1.4.3 색인",
    "\n# 주석\n[문서] 편집기에서 쓴 이름",
    "Merge branch 'x'",
    'Revert "[문서] 08 갱신"',
    "fixup! [문서] 08 갱신",
])
def test_accepts(tmp_path, message):
    assert run(tmp_path, message).returncode == 0


@pytest.mark.parametrize("message", [
    "",
    "08 갱신",
    "docs: 08 갱신",
    "[docs] 08 갱신",
    "[채점] round30",
    "[문서]08 갱신",
    "[문서] ",
    "문서 [문서] 08 갱신",
    "08 갱신\n\n[문서] 본문에만 있는 종류",
])
def test_rejects_with_the_list_of_kinds(tmp_path, message):
    result = run(tmp_path, message)
    assert result.returncode == 1
    assert "채점결과" in result.stderr
