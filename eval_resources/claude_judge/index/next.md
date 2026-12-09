# 채점 색인: 다음 버전(tag 전)

`scripts/judge_index.py`가 만든다.

- **초기 상태**: `round28` (v1.4.2의 마지막 공식 채점)
- **마지막 공식 채점**: `round29`
- (복원): 시점은 그 폴더를 추가한 commit 날짜이고, 변경 내용은 문서에서 복원했다.

## 공식 채점

| 시점 | 채점 | 직전 | 루브릭 | 채점기 변경 | 환경 변경 | 대상 | 이유 | 결과(HTML) |
|---|---|---|---|---|---|---|---|---|
| 2026-11-29 (복원) | `round28` (초기 상태) | — | v6.3 | — | — | — | v1.4.2의 마지막 공식 채점 | [eval_20261129_multi_agent](../round28/report_eval_20261129_multi_agent.html)<br>[eval_20261129_two_stage](../round28/report_eval_20261129_two_stage.html) |
| 2026-11-30 (복원) | `round29` | `round28` | v6.3 | — | 새로 만든 답변 teamcmp_20261130<br>팀 code(RAG_project ce26e16)를 현재 DB 복사본으로 실행, 생성 model gpt-oss:20b-batch256 | teamcmp_20261130: team_on_cur_db (40개) | 팀 process를 같은 DB, 단축 경로 켬, v6.3으로 비교 | [teamcmp_20261130_team_on_cur_db](../round29/report_teamcmp_20261130_team_on_cur_db.html) |

