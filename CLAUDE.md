# hierarchical-md-rag

이 저장소에서 작업할 때 항상 지키는 규칙이다.

## 모델 역할: GPT는 생성, Claude가 채점

- **GPT(local `gpt-oss:20b`)는 답변 생성 전용이다.** 질의응답, 근거 압축 등 RAG process의 생성 호출에만 쓴다.
- **채점(Judge)은 항상 Claude가 한다.** `gpt-oss:20b`로 채점하지 않는다. 성능이 낮고, 자기가 만든 답변을 스스로 채점하게 되기 때문이다.
- 별도의 API 키를 쓰지 않고, **격리한 Claude 호출로 채점한다**(`scripts/judge_grade.py`: 지시 파일·memory·도구 없는 `claude -p`). 저장된 답변을 시스템·실행 식별 없이 섞어 넘기고, 같은 rubric(`src/evaluation/llm_judge.py`의 4개 축, 0\~5점)으로 채점한다. 내보내기와 가져오기는 `scripts/claude_judge.py`.
- 채점 전에 원본 검증 결과를 채점 입력에 붙인다(`scripts/judge_verify.py`). 검증자에게는 질문만 준다.
- 채점 전에 질문만 보고 사용자가 묻는 정보를 정해 채점 입력에 붙인다(`scripts/judge_ask.py`). Correctness와 Answer coverage는 이것으로 판단한다.
- 채점자, 검증자, 질문 단계의 지시문은 `.claude/agents/rag-judge.md`, `rag-verifier.md`, `rag-asker.md`에만 둔다.
- 보고하는 모든 점수 문서에 "심사: Claude(격리 호출)"을 명시한다. 예전 `gpt-oss:20b` 채점값은 참고용으로 표시해서만 남긴다.
- `scripts/run_experiment.py evaluate`는 Claude 채점 cache가 없으면 gpt-oss로 대신 채점하지 않고 멈춘다. `scripts/eval_retrieval.py`의 `--judge_model` 경로는 팀에서 가져온 것이라 보고용 점수에 쓰지 않는다.
- 최종 채점 결과도, 추가 개선 여부의 판단도 항상 Claude 채점을 기준으로 한다(2026-11-02 사용자 확정). gpt-oss 채점은 Correctness를 평균 0.1점 낮게 매기고(같은 답변 120건 중 차이 난 26건에서 19건) Context relevance는 크게 후하게 매겼다.

## 현재 점수의 위치

- **현재 점수, 시간, token, 환산 요금은 `docs/07_결과.md`의 "현재 결과" 절 하나에만 있다.** 점수를 물으면 이 절의 값과 run id를 답한다.
- 다른 문서, 다른 절, `eval_resources/experiment_runs/`의 다른 run id는 이전 기록이거나 시험 실행이다. 그중에서 현재 값을 고르지 않는다.
- `eval_resources/eval_history.jsonl`은 전체 실행의 이력이고, 마지막 줄이 07의 현재 값이다.
- 채점 기준은 팀 rubric과 승인받은 추가 기준 5개다(`docs/judge_rules.md`). 점수에 영향을 주는 변경은 원문이나 code를 보이고 승인받는다.
- 루브릭 버전의 큰 번호는 프로젝트 버전이 바뀔 때만 올린다. 같은 프로젝트 버전 안의 변경은 소수점 뒤를 올린다(`v6.1`, `v6.2`, `v6.3`).
- 새로 채점해 보고할 때는 07의 "점수를 갱신할 때" 순서를 따른다. 일부 문항만 채점한 값은 "현재 결과"에 섞지 않는다.

## 문서 표기 규칙

- 범위는 `-`가 아니라 `~`로 쓴다. 예: `1~5`, `4.8~5.0`, `2026-08-08 ~ 08-09`.
- 본문과 표에서는 `~`를 `\~`로 escape해서 쓴다(`1\~5`). 한 줄에 `~`가 둘 이상이면 Markdown 미리보기가 그 사이를 취소선으로 그리기 때문이다.
  코드 조각(backtick)과 코드 블록(mermaid 포함) 안에서는 escape하지 않는다.
- 날짜(`2026-11-24`), 번호(`4-1`, `2-1`), 식별자(`R26BK01672953-000`), 코드는 범위가 아니므로 `-`를 그대로 둔다.
- 새로 쓰거나 고치는 모든 문서(README, `docs/`, `EXPERIMENTS.md` 등)에 적용한다.
