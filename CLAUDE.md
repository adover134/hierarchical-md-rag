# hierarchical-md-rag

이 저장소에서 작업할 때 항상 지키는 규칙이다.

## 모델 역할: GPT는 생성, Claude가 채점

- **GPT(local `gpt-oss:20b`)는 답변 생성 전용이다.** 질의응답, 근거 압축 등 RAG process의 생성 호출에만 쓴다.
- **채점(Judge)은 항상 Claude가 한다.** `gpt-oss:20b`로 채점하지 않는다. 성능이 낮고, 자기가 만든 답변을 스스로 채점하게 되기 때문이다.
- 별도의 API 키를 쓰지 않고, **격리한 Claude 호출로 채점한다**(`scripts/judge_grade.py`: 지시 파일·memory·도구 없는 `claude -p`). 저장된 답변을 시스템·실행 식별 없이 섞어 넘기고, 같은 rubric(`src/evaluation/llm_judge.py`의 4개 축, 0\~5점)으로 채점한다. 내보내기는 `scripts/claude_judge.py`, 점수는 채점 폴더의 `results.json`에만 둔다.
- 채점 전에 원본 검증 결과를 채점 입력에 붙인다(`scripts/judge_verify.py`). 검증자에게는 질문만 준다.
- 채점 전에 질문만 보고 사용자가 묻는 정보를 정해 채점 입력에 붙인다(`scripts/judge_ask.py`). Correctness와 Answer coverage는 이것으로 판단한다.
- 채점자, 검증자, 질문 단계의 지시문은 `.claude/agents/rag-judge.md`, `rag-verifier.md`, `rag-asker.md`에만 둔다.
- 보고하는 모든 점수 문서에 "심사: Claude(격리 호출)"을 명시한다. `gpt-oss:20b` 채점값은 채점기와 생성기를 나누는 원칙을 어긴 잘못된 채점이라 남기지 않는다(2026-12-09 삭제).
- `scripts/run_experiment.py evaluate`는 Claude 채점 폴더(`eval_resources/claude_judge/round*`)에 점수가 없으면 gpt-oss로 대신 채점하지 않고 멈춘다. `scripts/eval_retrieval.py`의 `--judge_model` 경로는 팀에서 가져온 것이라 보고용 점수에 쓰지 않는다.
- 최종 채점 결과도, 추가 개선 여부의 판단도 항상 Claude 채점을 기준으로 한다(2026-11-02 사용자 확정). gpt-oss 채점은 Correctness를 평균 0.1점 낮게 매기고(같은 답변 120건 중 차이 난 26건에서 19건) Context relevance는 크게 후하게 매겼다.

## 현재 점수의 위치

- **현재 점수, 시간, token, 환산 요금은 `docs/07_결과.md`의 "현재 결과" 절 하나에만 있다.** 점수를 물으면 이 절의 값과 run id를 답한다.
- 다른 문서, 다른 절, `eval_resources/experiment_runs/`의 다른 run id는 이전 기록이거나 시험 실행이다. 그중에서 현재 값을 고르지 않는다.
- `eval_resources/eval_history.jsonl`은 전체 실행의 이력이고, 마지막 줄이 07의 현재 값이다.
- 채점 기준은 팀 rubric과 승인받은 추가 기준 5개다(`docs/judge_rules.md`). 점수에 영향을 주는 변경은 원문이나 code를 보이고 승인받는다.
- 루브릭 버전의 큰 번호는 프로젝트 버전이 바뀔 때만 올린다. 같은 프로젝트 버전 안의 변경은 소수점 뒤를 올린다(`v6.1`, `v6.2`, `v6.3`).
- 새로 채점해 보고할 때는 07의 "점수를 갱신할 때" 순서를 따른다. 일부 문항만 채점한 값은 "현재 결과"에 섞지 않는다.

## 버전과 branch

- `main`은 `two_stage` 경로만, `multi-agent`는 전부를 담는 별개의 branch다. 작업은 `multi-agent`에서 한다.
- 프로젝트의 시작(README를 처음 만든 commit)은 tag `v0.0.0`이다. release branch는 만들지 않는다.
- 버전을 확정하면 그 commit에 tag `v<버전>`을 붙이고, 같은 commit에서 `release_multi_agent/<버전>` branch를 만든다(예: `release_multi_agent/1.4.2`). 이전 버전은 모두 이 이름의 branch가 있다.
- 버전 확정은 사용자가 `/release-version <버전>`을 부를 때만 한다(절차는 `.claude/skills/release-version/SKILL.md`).
- push, tag, release branch 생성, branch 삭제, 변경을 버리는 명령(`reset --hard`, `clean -f`, `restore .`, `stash drop` 등)은 `.claude/hooks/git_guard.py`가 실행 전에 사용자에게 묻는다. 변경을 버리는 명령이면 묻기 전에 지금 파일이나 지울 stash를 `refs/restore/<시각>`에 저장한다(`git for-each-ref refs/restore`로 찾는다).
- 내장 명령 `/ship`과 `/steward`는 위의 확인 없이 commit하고 push할 수 있다.

## 채점 기록

- 채점 폴더(`eval_resources/claude_judge/<회차>`)의 파일은 정보마다 한 곳에만 둔다: `items.json`(채점 입력), `mapping.json`, `prompt.md`(보낸 system prompt), `meta.json`(시점, 이유, 직전 공식 채점과의 차이, 붙인 전처리 폴더, 호출 기록), `results.json`(점수), `report.html`.
- 채점 폴더에 쓸 때 이메일과 전화번호를 가린다(`***@도메인`, `043-***-****`). `scripts/claude_judge.py`의 `write_json`이 하므로, 채점 폴더의 JSON은 이 함수로만 쓴다. 담당자 이름은 가리지 못한다.
- 사람이 보는 채점 기록은 `report.html` 하나다(팀 보고서 형식, 채점 기록 → 점수 → 질문별 상세 → prompt → 맨 밑에 시간과 비용). `scripts/judge_grade.py`가 채점 뒤에 만든다(`--why`로 이유 한 줄).
- 원본 검증·질문 단계의 결과는 채점 폴더에 복사하지 않는다. `attach`는 meta.json에 폴더 이름만 적고, 채점할 때 붙인다.
- 색인은 버전 단위다(`eval_resources/claude_judge/index/`). 각 버전은 직전 버전의 마지막 공식 채점(초기 상태)에서 시작해 그 버전의 마지막 채점까지만 적는다.
- 버전을 확정할 때 tag를 붙인 뒤 `python scripts/judge_index.py release --version v<버전>`으로 그 버전의 색인을 만들어 commit하고, release branch는 그 commit에서 만든다. release branch를 만든 뒤 `python scripts/judge_index.py prune --dry-run`의 목록을 보이고 승인을 받아 `prune`한다.
- 채점기를 고치고 다시 채점했으면 commit이 둘이다. 점수에 영향을 주는 변경은 승인을 받기 전에는 commit하지 않는다.

## commit과 push

- **commit은 사용자의 상시 요청이다.** 세부 작업 하나가 끝나면 명령을 기다리지 않고 바로 commit하고, commit하기 전에는 다음 세부 작업의 파일을 고치지 않는다. 나중에 몰아서 하면 작업한 순서와 다르게 섞이기 때문이다.
- **push는 사용자가 명령할 때만 한다.** 요청이 끝나면 push하지 않은 commit의 이름을 알린다.
- 세부 작업은 다음 세 가지를 모두 만족할 때 끝난 것이다.
  1. 목적이 하나다: `[종류] 내용` 한 문장으로 쓸 수 있다.
  2. 확인했다: 관련 test를 통과했거나 결과를 직접 보았다.
  3. 그 상태로 동작한다: 여기서 멈추거나 이 commit만 되돌려도 깨지지 않는다.
- 요청을 받으면 세부 작업 목록을 먼저 보인다. code와 그 test, 그 기능의 설명 문서는 한 commit에 넣는다. code를 고치고 그 결과를 새로 냈으면 commit이 둘이다.
- 그 세부 작업에서 바꾼 파일만 이름을 지정해 넣는다(`git add -A`, `git commit -a`를 쓰지 않는다). 작업 전부터 바뀌어 있던 파일은 넣지 않고 알린다.
- 덜 끝났거나, test가 실패하거나, 승인을 기다리는 변경은 commit하지 않고 이유를 알린다.
- commit 이름의 내용은 한국어로 쓴다.
- commit 이름은 `[종류] 내용`이다. `.githooks/commit-msg`가 검사한다(clone마다 `git config core.hooksPath .githooks` 한 번). push하면 GitHub의 `commit-names` 검사가 같은 hook으로 한 번 더 본다. `--no-verify`로 건너뛰지 않는다.

| 종류 | 쓰는 때 |
|---|---|
| `[채점결과]` | 채점 점수와 그 기록(점수를 옮겨 적은 문서 포함) |
| `[채점변경]` | 채점 기준, 채점 지시문, 채점 code를 바꿈 |
| `[채점오류]` | 채점 과정의 잘못을 고침 |
| `[기능]` | 검색, 답변 생성 등 그 밖의 code와 지시문 |
| `[오류]` | 채점 밖의 잘못을 고침 |
| `[문서]` | 사람이 읽는 문서만 바꿈 |
| `[설정]` | hook, skill, CLAUDE.md, 환경 설정 |
| `[버전]` | 버전 확정, 이전 버전 정리 |

- commit을 찾을 때는 이름의 첫 줄에서 종류를 찾는다(`git log --format='%h %ad %s' --date=short`에서 거른다. `--grep`은 본문까지 찾는다).
  - "채점 결과만": `[채점결과]`.
  - "채점 과정에 오류가 있는 것 같다": `[채점오류]`는 이미 고친 것이다. `[채점결과]`에서 점수가 이상해진 때를 찾고, 그 직전 정상 채점부터 그때까지 채점 code와 지시문(`scripts/*judge*`, `src/evaluation/`, `.claude/agents/`)을 바꾼 commit을 모두 본다.
  - 2026-12-10 이전의 commit은 옛 이름(`docs(eval)`, `feat(eval)`, `fix(judge)` 등)이라 경로로도 찾는다.
- 보고할 때 commit은 아이디가 아니라 이름으로 말한다.

## 문서는 버전 단위로 관리한다

- 문서는 지금 버전의 상태와 이번 버전에서 바꾼 것만 담는다. 이전 버전의 내용, 이전 버전과의 비교, 이전 버전의 문서나 채점 회차를 가리키는 말은 넣지 않는다. 이전 버전의 문서는 `release_multi_agent/<버전>` branch에 있다.
- 같은 버전 안의 비교(그 버전의 초기 상태부터 마지막 채점까지, 예: 07의 직전 채점과의 대조, 이전 실행의 점수)는 남긴다.
- code 주석이 버전이 바뀌어 사라진 문서를 가리키면, 그 문서가 있는 버전의 branch를 가리키게 고친다(예: `release_multi_agent/1.0`의 `docs/BUGFIXES.md`).
- 예외는 둘이다. README는 버전 목록과 요약(표), [08 버전과 branch](docs/08_버전과_브랜치.md)는 버전마다의 상세를 누적한다.
- 개선 기록 문서(채점기 개선, 수정 기록, 실험 기록 등)는 이번 버전에 그 개선이 생길 때 만든다. 버전을 확정하면 release branch에 남기고 `multi-agent`에서는 지운다.
- 원칙을 설명하는 문장("이 문서는 지금 버전만 다룬다" 등)이나 사족은 문서에 쓰지 않는다.

## 문서 표기 규칙

- 범위는 `-`가 아니라 `~`로 쓴다. 예: `1~5`, `4.8~5.0`, `2026-08-08 ~ 08-09`.
- 본문과 표에서는 `~`를 `\~`로 escape해서 쓴다(`1\~5`). 한 줄에 `~`가 둘 이상이면 Markdown 미리보기가 그 사이를 취소선으로 그리기 때문이다.
  코드 조각(backtick)과 코드 블록(mermaid 포함) 안에서는 escape하지 않는다.
- 날짜(`2026-11-24`), 번호(`4-1`, `2-1`), 식별자(`R26BK01672953-000`), 코드는 범위가 아니므로 `-`를 그대로 둔다.
- 새로 쓰거나 고치는 모든 문서(README, `docs/`, `EXPERIMENTS.md` 등)에 적용한다.
