---
name: release-version
description: 버전을 확정한다(tag, release branch, 문서 정리, push).
disable-model-invocation: true
argument-hint: "[<모듈>] <버전>"
---

버전 `$ARGUMENTS`를 확정한다. 각 단계의 결과를 보이고, 승인이 필요한 단계에서는 멈춘다.

맨 위에 `guard.sh`가 있으면 모듈 저장소다. 아래 "모듈 저장소"를 따른다. 없으면 이 절차를 따른다.

1. 확인: `multi-agent` branch이고 `git status --short`가 비었는지, test가 통과하는지,
   tag `v$ARGUMENTS`와 branch `release_multi_agent/$ARGUMENTS`가 local과 원격에 없는지 본다. 어긋나면 멈춘다.
2. 준비: 이전 버전 tag부터 지금 commit까지의 변경을 정리한다(색인과 문서를 정리한다).
   - `python3 "${CLAUDE_SKILL_DIR}/release.py" $ARGUMENTS`로 바뀔 버전 파일과 CHANGELOG 초안을 보이고, 승인을 받은 뒤 `--write`를 붙여 쓴다.
   - 초안은 commit 이름을 모은 것이다. 쓰는 사람에게 필요 없는 항목을 빼고 겹치는 것을 합친 diff를 보이고 승인을 받는다.
   - lock 파일(`package-lock.json`, `uv.lock` 등)에도 버전이 있으면 그 도구의 명령으로 갱신한다.
   - `python3 "${CLAUDE_SKILL_DIR}/release.py" $ARGUMENTS --check`가 통과하면 commit하고 tag `v$ARGUMENTS`를 붙인다.
3. 그 commit에서 branch `release_multi_agent/$ARGUMENTS`를 만든다.
4. `multi-agent`에서 지울 것(이전 버전의 산출물, 문서)을 목록으로 보이고 승인을 받은 뒤 지운다.
5. 문서 diff를 보이고 승인을 받은 뒤 commit한다.
6. 비밀값을 검사한 뒤 `multi-agent`, `release_multi_agent/$ARGUMENTS`, tag를 한 번의 `git push`로 올린다.
7. tag와 branch의 commit, 지운 것, 바꾼 문서를 보고한다.

## 모듈 저장소

버전은 `A.B.C`로 적는다. 인자가 둘이면 모듈의 버전, 하나면 main의 버전이다. 어느 쪽도 새 commit이나 PR을 만들지 않고, 지금 commit에서 release branch 하나를 만든다. branch 이름에 버전이 있으므로 tag는 붙이지 않는다. 만든 release branch는 바꾸거나 지울 수 없으므로, 고칠 것이 나오면 모듈 branch(또는 main)에서 고치고 새 버전을 만든다.

| | `/release-version core 1.0.0` | `/release-version 1.0.0` |
|---|---|---|
| 누가 | 모듈의 담당 | 팀장(저장소 관리자) |
| 어디서 | `core` branch | `main` |
| 만드는 branch | `core_release_v1.0.0` | `release_v1.0.0` |

1. 확인: 하나라도 어긋나면 멈춘다.
   - 지금 branch가 위 표와 같고 `git status --short`가 비었다. `git fetch origin` 뒤에 원격의 같은 branch와 같은 commit이다.
   - main이면 `gh api "repos/{owner}/{repo}" -q .permissions.admin`이 `true`다. 아니면 팀장이 해야 한다고 알린다.
   - 그 모듈의 test(main이면 모든 모듈의 test)가 통과한다.
   - 만들 branch가 local과 원격에 없다.
   - main이면 `python3 "${CLAUDE_SKILL_DIR}/release.py" <버전> --check`가 통과한다. 버전이 다른 파일이 있으면 여기서 고치지 않고 알린다.
2. 이전 release 뒤의 commit 목록을 보이고 승인을 받는다. 이전 release는 `git branch -r --list 'origin/<모듈>_release_v*' --sort=-v:refname`(main이면 `'origin/release_v*'`)의 첫 줄이다. 모듈이면 `git log <이전 release>..HEAD -- <모듈의 폴더>`로 본다.
3. `git branch <release branch>`로 만들고, 비밀값을 검사한 뒤 `git push origin <release branch>`로 올린다.
4. 만든 branch와 그 commit을 보고한다.
