---
name: release-version
description: 버전을 확정한다(tag, 색인, release branch, prune, 문서 정리, push).
disable-model-invocation: true
argument-hint: <버전, 예: 1.4.3>
---

버전 `$ARGUMENTS`를 확정한다. 각 단계의 결과를 사용자에게 보이고, 승인이 필요한 단계에서는 멈춘다.

1. 확인
   - 지금 branch가 `multi-agent`이고 `git status --short`가 비어 있다.
   - `pytest tests`가 통과한다.
   - tag `v$ARGUMENTS`와 branch `release_multi_agent/$ARGUMENTS`가 local과 원격(`git ls-remote`)에 없다.
   - 하나라도 어긋나면 멈추고 보고한다.
2. tag `v$ARGUMENTS`를 붙이고 `python scripts/judge_index.py release --version v$ARGUMENTS`로 그 버전의 색인을 만들어 commit한다.
3. 그 commit에서 `release_multi_agent/$ARGUMENTS` branch를 만든다.
4. `multi-agent`에서 `python scripts/judge_index.py prune --dry-run`의 목록을 보이고, 승인을 받은 뒤 `prune`한다.
   남는 것은 새 버전의 초기 상태, 그 채점이 쓴 원본 검증·질문 단계, `keep.json`의 폴더다.
5. 문서를 정리한다.
   - 이전 버전의 내용, 이전 버전과의 비교, 이전 버전의 문서나 채점 회차를 가리키는 말을 지운다.
   - README의 버전 표와 [08 버전과 branch](docs/08_버전과_브랜치.md)에는 이번 버전을 더한다.
   - 개선 기록 문서(채점기 개선, 수정 기록, 실험 기록 등)는 `multi-agent`에서 지운다. release branch에는 남는다.
   - 사라진 문서를 가리키는 code 주석은 `release_multi_agent/$ARGUMENTS`의 문서를 가리키게 고친다.
   - diff를 보이고 승인을 받은 뒤 commit한다.
6. commit에 비밀값이 없는지 검사한 뒤 `multi-agent`, `release_multi_agent/$ARGUMENTS`, tag `v$ARGUMENTS`를 한 번의 `git push`로 올린다.
7. 결과를 보고한다: tag와 branch의 commit, 지운 폴더 수, 바꾼 문서.
