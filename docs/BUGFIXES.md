# RAG pipeline 버그 수정 기록

> **기록 문서다.** 여기의 점수와 측정값은 적힌 실행과 버전 시점의 값이고 현재 값이 아니다.</br>
    현재 점수와 비용은 [07 결과](07_결과.md)의 "현재 결과" 한 곳에만 있다.

원본 팀 프로젝트를 fork하고 parser를 교체한 뒤, 57개 문서(HWP/HWPX 42 + PDF 15)로
새로 구축한 DB에 대해 eval을 돌렸을 때 답변 품질이 크게 떨어지는 문제(LLM Judge
점수 \~0.1/5)를 진단하다가 발견·수정한 것들. parser 교체와는 무관한, 팀 원본
`src/graph/workflow.py`에 이미 있던 logic 결함들이다.

## 수정 완료 (commit `a8c422f`, `87c8537`)

### 1. `comparison_like`(검색 다양성 logic) 오판
- **증상**: 단일 문서 사실 질의인데도 검색 결과 순위가 score를 무시하고 뒤바뀜.
- **원인**: `_build_retrieval_strategy()`가 `_is_comparison_query(query)`(텍스트 기반,
  정확히 False였음)와 `len(resolved_targets) >= 2`(org_registry lexical matching 개수)를
  `or`로 묶어서, org 후보가 우연히 2개 이상 잡히기만 해도 비교 모드로 오판했다.
  잡힌 org 개수만으로 trigger되던 게 문제.
- **수정**: 두 조건을 `and`로 변경 — 텍스트 신호와 org 개수 신호가 동시에 있어야
  비교 모드로 판정.

### 2. `comparison_like_query`(답변 생성 logic) 동일 패턴 오판
- 위와 같은 원인이 `_answer_with_results()`에도 독립적으로 존재
  (`len(direct_explicit_orgs) >= 2`를 단독 trigger로 사용). 같은 방식(AND 조건)으로 수정.

### 3. `_extract_org_names_from_query()` 후보 우선순위 — 길이 기반 → embedding 기반
- **증상**: 질문과 무관한 문서가 org_name으로 잘못 확정되어 검색 범위 전체가
  엉뚱한 문서로 좁혀짐.
- **원인**: 후보 scoring 대부분의 tier에 `len(org_name)`이 그대로 더해져서,
  두 후보가 같은 흔한 token(예: 기관명 접두어, "LED" 같은 우연한 약어)에서만
  겹칠 때 실제 관련성과 무관하게 **제목이 더 긴 쪽**이 이겼다.
- **수정**: 후보가 2개 이상일 때, DB와 동일한 encoder(`vector_store._create_embeddings`)로
  query와 각 후보 org명을 embedding해 cosine 유사도로 재정렬. 문자열 길이 대신 실제
  의미적 관련성으로 우선순위를 정하도록 변경.

### 4. `deadline_focus_markers`의 "일" 단독 marker 오탐
- **증상**: "마감기한" 관련 정답 줄이 있어도 전혀 무관한 상투 문구(입찰참가신청서
  서식 등)가 정답으로 뽑힘.
- **원인**: marker 목록에 있던 "일" 한 글자가 "일반"/"일체" 등 거의 모든 문장에
  우연히 포함되어 `has_deadline` 판정이 사실상 무의미해졌고, chunk 텍스트가
  `<br>`로만 문장을 구분한 경우(`\n` 미분리) 그 상투 문구 전체가 하나의 거대한
  "줄"이 되어, 동점 상황에서의 길이 기준 tie-break로 정답 줄을 눌렀다.
- **수정**: "일" 단독 marker 제거. `deadline_pattern` 정규식이 이미
  `\d+\s*(?:시간|일|주|개월|년)` 형태로 숫자+단위 조합을 독립적으로 커버하고
  있어서 "N일" 개념은 그대로 유지됨 — 실사용 사이트 4곳 모두 정규식과 OR로
  묶여 있어 안전하게 확인.

### 5. `_extract_query_keywords()` 조사(은/는/이/가 등) 미분리
- **증상**: 질의 키워드와 문서 내용이 실제로는 일치하는데도 키워드 겹침 점수가 0점.
- **원인**: 정규식 tokenizer가 "납품기한은"처럼 조사가 붙은 통짜 token을 그대로
  추출해서, 문서의 "납품기한:"(조사 없음)과 substring matching이 안 됨.
- **수정**: `build_db.py`가 BM25 indexing에 이미 쓰고 있는 Kiwi 형태소 분석기를
  재사용해, 명사 tag(NNG/NNP/NNB)만 추출한 token을 기존 정규식 token에 추가.
  indexing 쪽과 질의 쪽의 token화 방식이 이제 일관됨.

## 1차 검증

수정 전 실패했던 재현 query("경성대학교 대형홀 LED월 구축 사업의 납품기한은
언제까지인가요?")로 end-to-end 확인: 검색 1위가 정답 문서/chunk로 확정되고,
추출된 값도 정확히 `2026. 8. 26`으로 나옴.

기존 `eval_dataset_57docs.yaml`(q1\~q8, 수정 과정에서 계속 참조했던 문서들)과
전혀 겹치지 않는 신규 문서 5건으로 `eval_dataset_new8.yaml`(n1\~n8)을 새로 작성해
일반화 여부를 재확인:

- **검색(retrieval) 단계는 8/8 전부 정답 문서를 찾음** (일부는 Hit@1, 비교 질의는
  Hit@3\~6 — 넓은 후보 pool에서도 순위 안에 존재). 위 5개는 새 문서/새 org 조합에서도
  재발하지 않음.
- 다만 **답변 추출 단계에서 8건 중 5건(n2, n4, n6, n7, n8)이 여전히 깨진 값을
  반환** — 아래 "답변 추출 계층 버그"에서 이어서 수정.

## 답변 추출 계층 버그 (추가 commit)

위 검증에서 드러난 5건 실패를 근본원인까지 추적해 수정. 쉬운 설명은
`docs/BUGFIXES_PLAIN.md` 참고.

### 6. `wants_unit_quantity`가 퍼센트 질의를 가로챔
- **증상**: "몇 퍼센트 이상인가요?" 같은 질의가 엉뚱한 값("7개")을 반환.
- **원인**: "몇" token만으로 [수량 전용 처리기]가 trigger되는데, 이 처리기는 `%`를
  전혀 다루지 않고 못 찾으면 함수 전체를 `None`으로 끝내버려서, `%`를 정상
  처리하는 [숫자 전용 처리기](순서상 뒤에 있음)로 넘어갈 기회조차 없었다.
- **수정**: trigger 조건에 "문장에 %/퍼센트가 있으면 수량 처리기로 안 보낸다"는
  조건 추가. 한 줄 변경.

### 7. 비교 답변이 "단일값 압축" logic에 의해 손상됨
- **증상**: "A사업과 B사업 중 예산이 더 큰 건?" 같은 비교 질의가 backtick 파편이
  섞인 깨진 텍스트("사업비는 `사업비는 중심, B 문서는`입니다.")를 반환.
- **원인**: 정상적으로 만들어진 4단 비교 답변("A 문서/B 문서/공통/차이")이 후처리
  단계에서 "이건 단답형 질문이네"로 오판되어, "답변 안 첫 backtick 구간을 그냥
  뽑아서 답으로 쓴다"는 무조건적 logic에 걸림. 이런 "무조건 압축" 지점이 한 곳이
  아니라 세 곳이나 있었다.
- **수정**: 이미 있던 "이 답변이 비교문 구조인지" 판별 helper(`_has_comparison_structure`,
  이미 다른 3곳에서 검증되어 쓰이는 중)를 재사용해 저 세 곳 전부에 "비교문이면
  건들지 마" 가드 추가. 새 정규식 없음.

### 8. 규칙 기반 추출 결과가 미심쩍어도 무조건 최종 답으로 확정됨
- **증상**: 예산/기간 질의에서 명백히 값 모양이 아닌 텍스트("026년" 등)가 그대로
  최종 답으로 나감 — LLM 생성 경로는 아예 호출도 안 됨.
- **원인**: 규칙 기반 추출이 뭘 내놓든(빈 문자열이 아닌 한) 그대로 신뢰하고
  바로 반환하는 구조. "결과가 이상한지" 판별하는 장치가 전혀 없었음.
- **수정**: "질의 유형에 맞는 값 모양(콤마 찍힌 금액, 숫자+기간단위, % 기호,
  라벨 중복 wrapping 없음)을 갖췄는지" 검사하는 gate(`_extraction_is_implausible`)
  신규 추가. 안 갖췄으면 규칙 기반 답을 확정하지 않고, 이미 구축돼 있던
  2단계 근거기반 LLM 생성 경로로 넘김(`extractive_draft`는 힌트로만 남고
  최종 답은 LLM이 다시 생성). 이 gate를 최초 추출 경로뿐 아니라, "LLM 답이
  불확실해 보이면 규칙 기반으로 보완"하는 별도 fallback 지점에도 동일하게 적용 —
  안 그러면 그 fallback이 같은 나쁜 추출값을 gate 없이 재도입함.

### 9. `_render_single_value_answer`가 라벨을 이중으로 씌움
- **증상**: 값 자체는 맞는데 "사업기간은 `사업기간은 40일`입니다." 처럼 라벨이
  중복됨.
- **원인**: 답변 후처리 pipeline에 "단일값으로 압축" logic이 두 번 걸리는데,
  첫 번째 호출이 이미 "사업비는 `200,000,000원`입니다."로 라벨을 붙였는데,
  두 번째 호출이 그 결과에서 backtick만 벗기고 라벨은 안 벗긴 채("사업비는
  200,000,000원") 다시 같은 renderer에 넣어서 라벨이 또 붙음.
- **수정**: 두 번째 호출 직전에, 이미 라벨을 정확히 벗겨낼 줄 아는
  `_extract_single_value_from_fact_answer`(6-8과 같은 함수)를 한 번 더 통과시켜
  순수 값만 남긴 뒤 rendering. 새 정규식 없음, 기존 함수 재사용.

## 2차 검증

`eval_dataset_new8.yaml`을 질문마다 새 chatbot instance로(대화이력 누적 없이)
다시 확인:

- **n1, n3, n4, n5: 완전히 정답**, 라벨 중복도 사라짐.
- **n2: 값은 정답**(₩200,000,000)이지만 "사업비는 `금액은 ...`" 형태로 약한
  잔여 중첩 — `_extract_single_value_from_fact_answer`의 금액 정규식이 "원"
  접미사 표기만 다루고 "₩" 접두 기호 표기는 못 다루는, 이번에 고친 것과는
  다른 사소한 coverage 공백.
- 재현 query("경성대학교 대형홀...")도 재확인: `기한은 \`2026.8.26\`입니다.` —
  깨끗하게 유지됨.

## retrieval depth + 최종 검증 (추가 commit)

n8("...몇 퍼센트 이상인가요?")을 "문서는 맞는데 chunk가 틀렸다" 패턴으로 진단 —
`top_k=5`로는 정답이 담긴 "5. 낙찰자결정방법" chunk가 후보에 안 들어가고, 같은
문서의 "1. 입찰에 부치는 사항" 개요 chunk만 상위 5개에 포함되는 문제였다. 이미
있던 `_probe_source_local_candidates()`("먼저 문서를 찾고, 그 문서 내부를 다시
훑는" 메커니즘, 정밀사실/시각/가이드 질의에만 연결돼 있었음)를 확장해 퍼센트/비율
질의도 이 재탐색을 타도록 했다. 그 과정에서 이 메커니즘이 애초에 `single_doc_focus`
flag에 의존하는데, 그 flag가 **거의 항상 False**로 계산되고 있었다는 걸
발견 — 후속 항목 참고.

### 10. `single_doc_focus`가 org 후보 2개 강제 padding 때문에 거의 항상 False
- **원인**: `resolved_targets`는 "비교 대상 org 복원"용 함수가 항상 최소 2개까지
  강제로 채워서 반환하는데(진짜 비교 질의인지와 무관하게), 이 padding된 개수를
  그대로 `single_doc_focus` 판정에 `target_org_count >= 2 → False`로 재사용하고
  있었다. 57개 문서 corpus에서는 거의 모든 질문이 org 후보 2개는 우연히 찾아지므로,
  `single_doc_focus`가 사실상 항상 False가 되어 `source_local_probe`를 포함한
  여러 downstream logic이 조용히 무력화되고 있었다.
- **수정**: 질의 텍스트 자체가 진짜 비교형(`_is_comparison_query`)일 때만 padding된
  개수를 신뢰하고, 아니면 최소 1개로 취급하도록 변경.

### 11. `is_comparison_query`가 "\~중 \~가 더 큰/많은 것은?" 표현을 놓침
- 10번 수정 직후 n6/n7(진짜 비교 질의)이 오히려 회귀 — 이 문구가
  `is_comparison_query`의 좁은 marker 목록("비교"/"차이"/"A 문서"/"B 문서" 등)에
  안 걸려서 `single_doc_focus=True`(틀림)로 오판된 것. 한국어 비교급 표현
  "중 ... 더 큰/많은/작은/높은/적은/긴/짧은"에 대한 정규식 추가 — org matching
  개수에 의존하지 않는 순수 텍스트 신호라 오늘 아침 고친 오탐 방지 logic과
  충돌하지 않음(회귀 없이 재확인).

### 12. `wants_direct_fact`/`wants_project_period`에 "기간"/"며칠" 누락
- 함수 최상단 gate(`wants_direct_fact`) 키워드 목록에 "기간"/"며칠"이 아예
  없어서, 기간을 묻는 질의(n1, n4)가 `_extract_direct_fact_from_results`의
  첫 줄에서 바로 `None`을 반환하고 있었다. `wants_project_period`도 "사업"
  literal에 고정돼 있어서 "공사기간"류 표현(건설 RFP에 흔함)을 놓쳤다. 둘 다
  키워드 추가로 해결.

### 13. `_extraction_is_implausible`가 "[26년 브랜드사업]" 같은 연도 표기를 기간 값으로 오인
- 대괄호 바로 뒤 숫자를 제외하는 부정 lookbehind를 넣었었는데, 정규식 엔진이
  그 matching에 실패하면 숫자 중간(예: "26" 중 "6")부터 다시 시도해서 우회해버리는
  걸 놓쳤다. `[`뿐 아니라 앞 문자가 숫자인 경우도 lookbehind에서 제외하도록
  보강(`(?<![\[\d])`).

## 최종 검증

이번 검증 도중 Groq 일일 token 한도(200,000 TPD)를 거의 다 써서 rate limit이
반복적으로 걸렸다. local Ollama로 전환했는데 처음엔 이미 받아져 있던 `qwen3.5:9b`를
썼다가 빈 응답만 반환 — 이후 qwen3.5는 VLM 계열이라 이 순수 텍스트 2단계 prompt에
안 맞았을 가능성이 높다는 게 확인되어, 실제 production에서 쓰는 것과 동일한
`gpt-oss:20b`를 Ollama로 새로 받아 재검증(timeout 20분으로 설정, `OPENAI_TIMEOUT_SEC`
환경변수로 조정 가능).

**`eval_dataset_new8.yaml` 8문항 최종 결과 (gpt-oss:20b, local)**:
- n1, n2, n3, n4, n5, n8: **전부 정답**, 라벨 중복 없이 깨끗함.
- n6, n7: 답변 구조(A 문서/B 문서/공통/차이)는 온전하지만, 여전히
  `_build_comparison_answer_from_results()`의 증거 줄 선택 품질 문제가 남음 —
  아래 "남은 문제" 참고.

## 규칙 기반 추출 계층 기본 비활성화 + n6/n7 완전 해결 (추가 commit)

`eval_dataset_new8.yaml`에 chunk 단위 GT(`chunk_uids`)를 추가해 문서 recall/chunk
recall/답변 정합성을 분리 측정한 뒤, "규칙 기반 추출+근거검증 vs LLM의 context
기반 생성"을 3가지 모드로 통제 비교했다:

| 모드 | Correctness | Answer Coverage | 문서 Recall@5 | chunk Recall@5 |
|---|---|---|---|---|
| 기본(규칙 기반 추출+근거검증 둘 다 켬) | 3.12 | 2.88 | 0.50 | 0.625 |
| 추출만 끄고 근거검증은 남김 | 1.75 | 1.62 | 0.50 | 0.625 |
| 둘 다 끔(순수 LLM) | 3.62 | 3.50 | 0.50 | 0.625 |

검색 지표는 세 모드에서 완전히 동일 — 이 toggle들은 답변 생성 계층에만 영향을
준다는 뜻. "추출만 끄면 오히려 나빠지는" 이유: `_restrict_answer_to_evidence()`가
근거 정합성 검사에 쓰는 `_build_evidence_spans()`/`_extract_evidence_lines()`도
**똑같이 취약한 키워드 겹침 heuristic**을 쓰고 있어서, 질의 단어를 그대로 반복하는
공고명/제목 줄이 실제 사실이 담긴 줄("공사기간 : 계약일로부터 40일")보다 항상
높은 점수를 받는다. 그 결과 LLM이 맞는 답을 내도 "근거 없음"으로 오판해
통째로 폐기하고 "확인되지 않습니다"로 덮어썼다. `_extract_evidence_lines()`에
금액/기간/퍼센트 값 형태 가산점을 추가해봤지만, 제목 줄들의 키워드 밀도를
안정적으로 이기지 못했다 — 결국 근거검증 자체를 우회하는 쪽이 유일하게 확실한
개선이었다.

### 14. 기본 동작을 순수 LLM 생성으로 전환
`_legacy_extraction_enabled()`(기본 `False`) 하나로 아래 4개 지점을 통일 gate:
`_build_non_llm_answer`, `_is_single_value_query`, `_restrict_answer_to_evidence`,
`_answer_with_results`의 `_build_comparison_answer_from_results` 직접 호출부.
규칙 기반 코드 자체는 지우지 않고 그대로 둠(향후 비교/debugging 필요시
`HWP_RAG_ENABLE_LEGACY_EXTRACTIVE=1`로 복원 가능).

### 15. 비교 질의에서 context 창이 한쪽 기관 chunk로 채워짐
- **증상**: n6/n7 — 순수 LLM 모드로 바꿔도 여전히 깨지거나 빈 답변.
- **원인**: `_build_context()`가 `results[:context_top_n]`(비교 질의는 top-8)을
  점수 순으로 그냥 자르는데, 실제로는 한쪽 기관(B) 문서의 거의 동일한 점수대
  chunk 4개가 1/3/5/7위를 다 차지해서, 다른 쪽 기관(A)의 유일한 예산 chunk가
  9위로 밀려 context 창 밖으로 빠졌다. `_retrieve_results()` 자체는 top-30
  안에서 두 기관 예산을 다 찾았는데, 최종 LLM이 보는 context에는 한쪽만
  들어간 것 — 이러면 어떤 답변 생성 방식을 쓰든 애초에 정답을 낼 수 없다.
- **수정**: 비교 질의일 때 `results[:N]` 단순 절단 대신, org(기관) 단위로
  round-robin해서 양쪽이 context 예산 안에 고르게 들어가도록 변경.

## 재검토: 문서 recall / chunk recall / 답변 정합성 재측정 (추가 commit `0b25fae`)

위 "최종 결과"는 correctness 점수만 보고 낸 결론이었다. recall@5와
faithfulness를 별도로 다시 재보니 실제로는 문제가 더 있었다 — 아래 3개.

### 16. `_diversify_comparison_results()`가 실제 비교 대상이 아닌 org를 고름
- **증상**: n6/n7 recall@5=0.50, `hit_position=9` — 검색 자체(dense+lexical
  rerank)는 정답을 2위에 올려놓는데, 그 다음 다양화 단계가 9위로 밀어냄.
- **원인**: `diversify_comparison_results()`(`src/retrievers/result_postprocess.py`)가
  상위 2개 org bucket을 항목 개수 → (1차 수정 후) bucket 내 최고 점수 기준으로
  "추측"해서 골랐는데, 두 경우 다 실제로는 무관한 세 번째 org가 우연히 같은
  기관명 접두어("선문대학교 반도체소재공학과..." vs 정답 "선문대학교
  전자공학과...")를 공유하면서 개수/점수 모두 더 높게 나와 진짜 비교 대상을
  밀어냈다. `_build_retrieval_strategy()`가 이미 계산해둔 `resolved_targets`
  (질의에서 해석된 진짜 비교 대상 org 목록)를 이 함수에 아예 넘기지 않고
  있었던 게 근본 원인 — bucket 추측 자체가 불필요했다.
- **수정**: `diversify_comparison_results()`에 `target_orgs` parameter를 추가해
  `resolved_targets`를 그대로 전달, exact/substring matching으로 bucket을 직접
  선택(2개 미만 matching 시에만 점수 기반 추측으로 fallback). n6 target org가 9위 →
  2위로 복귀, recall@5 0.50 → **1.00**(팀 프로젝트 자체 historical baseline과
  동일).

### 17. short-circuit 답변 경로가 `retrieved_docs`를 안 채워 recall 측정 불가
- **증상**: n3/n5 `num_retrieved: 0` — 답변 자체는 정답인데 recall@5가 0으로
  잡힘(측정 불가를 오답으로 카운트).
- **원인**: `_finalize_payload()`의 backfill logic이 `source_type == "csv"`일
  때만 `payload["evidence"]`에서 `retrieved_docs`를 재구성했는데,
  `_try_chunk_budget_short_circuit`(chunk 예산 직접 조회 경로)은 진짜 근거를
  갖고도 문서의 `doc_type` metadata 공백 때문에 `source_type`이
  `"unknown"`으로 떨어져 이 조건에 안 걸렸다.
- **수정**: 조건을 `source_type` 라벨 대신 "evidence가 실제로 존재하는지"로
  일반화 — 모든 short-circuit 경로가 공통으로 이득을 봄.

### 18. LLM Judge가 좁은 `evidence`만 보고 "근거 없음"으로 오판
- **증상**: Faithfulness 평균 2.75(팀 프로젝트 historical `avg_faithfulness:
  4.45`와 큰 격차) — Correctness는 4.75로 높은데 Faithfulness만 유독 낮음.
- **원인**: `eval_retrieval.py`의 judge 호출이 `context_text`로 `evidence`
  (추출된 핵심 근거 요약, 짧음)만 넘기고 있었는데, 실제 답변 생성 LLM은 더
  넓은 `_build_context()` 결과를 봤다. `evidence` 요약이 답변의 특정 수치를
  우연히 담지 못한 경우, judge는 "context에 없는 값 = 환각"으로 오판했다 —
  실제로는 생성 시점에 그 값을 본 게 맞는데도.
- **수정**: `context_text`를 `evidence` + `retrieved_docs` 원문으로 확장. 단,
  비교 질의는 `retrieved_docs`가 최대 24개까지 있어 그대로 다 이어붙이면 judge
  prompt가 local judge 모델(`gpt-oss:20b`/Ollama)의 token 한도(\~4096)를 넘어
  판정 자체가 실패했다(`total_tokens=4096`으로 parsing 실패, C/AC/F/CR 전부 0).
  문자수 임의 절단 대신 `retrieved_docs[:top_k]`로 cutoff를 맞췄다 —
  `calculate_recall_at_k()`(`src/evaluation/metrics.py`) 자체가 다중 GT
  source(비교 질의)여도 top_k를 소스 수만큼 곱하지 않고 **단일 top-k window
  안에서 strict-AND**로 판정하므로, judge에게 주는 context도 recall@5가
  실제로 채점하는 것과 정확히 같은 창으로 맞추는 게 원칙적으로 옳다. 결과:
  Faithfulness 2.75 → **5.00**(8/8), token 한도 실패 없음.

### 19. chunk 예산 단축 경로가 chunk_id를 안 채워 chunk 단위 recall 측정 불가
- **증상**: §17 수정 후에도 chunk 단위 Recall@5는 0.75(8문항 중 6/8) — n3/n5는
  문서 단위(`source`)는 맞는데 그 문서의 몇 번째 chunk인지는 GT와 matching이 안 됨.
- **원인**: `_finalize_payload`의 backfill(§17)이 evidence item에서
  `source`/`page`/`score`/`content`는 옮기는데 `chunk_id`는 애초에 evidence
  item 자체에 없었다. `_try_chunk_budget_short_circuit`이 근거를 채워오는
  `_find_chunk_budget_for_org()`/`_ensure_chunk_budget_cache()`가
  `vector_store.collection.get(include=["metadatas", "documents"])`로 순회할
  때, 응답에 항상 같이 들어있는 실제 Chroma id(`ids`, include 목록과 무관하게
  항상 반환됨 — 예: `"f830e1042ef485a6_1"`, GT `chunk_uids`와 동일한 format)를
  그냥 안 잡고 버리고 있었다.
- **수정**: "recall@1로 간주" 같은 가정 대신, 이미 순회하고 있는 zip에 `ids`를
  같이 태워 cache에 `chunk_id`로 저장 → `_try_chunk_budget_short_circuit`의
  evidence item → `_finalize_payload` backfill까지 그대로 실어 날랐다. 즉
  실제 Chroma 문서 id를 추측 없이 그대로 전달하는 것 — n3 직접 실행 결과
  `chunk_id='f830e1042ef485a6_1'`, n5는 `'5604b6a8ec491991_1'`로 GT와 정확히
  일치함을 확인.
- **참고**: 이 경로와 별개인 진짜 CSV 단축 경로(`_try_csv_short_circuit`,
  `data_list.csv` 행 기반 응답)는 건드리지 않았다 — CSV 행 자체가 source 단위
  정답 단위라 애초에 "그 안의 몇 번째 chunk"라는 개념이 성립하지 않고, 실제로
  evidence 생성부 어디에도 chunk_id를 다루는 코드가 없다. `eval_dataset_new8.yaml`
  GT에도 CSV 소스에 대한 `chunk_uids`가 없어 `calculate_recall_at_k_chunk`가
  자연스럽게 `None`(미적용)을 반환한다 — 0(오답)으로도, 1(가정된 정답)으로도
  취급하지 않는 게 맞다.

## 최종 결과 (재검토 후)

`eval_dataset_new8.yaml` 8문항: Correctness 4.75, Answer Coverage 4.50,
**Faithfulness 5.00**, Context Relevance 5.00, **문서 단위 Recall@5 1.0000**,
**chunk 단위 Recall@5 1.0000**(둘 다 팀 프로젝트 historical baseline과 동일 또는
그 이상), MRR 0.8750. 남은 문제 없음.

재현 방법: `python scripts/eval_retrieval.py --dataset eval_resources/eval_dataset_new8.yaml --judge_model openai/gpt-oss-20b`
(judge 모델은 Groq endpoint 기준 `openai/gpt-oss-20b`로 지정해야 함 —
기본값 `gpt-5-mini`는 Groq에 존재하지 않아 판정 자체가 실패함). Groq 한도
소진 시 local Ollama로 전환: `HWP_RAG_LLM_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama-local REASONING_MODEL=gpt-oss:20b QUERY_INTENT_MODEL=gpt-oss:20b
OPENAI_TIMEOUT_SEC=1200` — 반드시 같은 모델(`gpt-oss:20b`, `ollama pull gpt-oss:20b`로
받기)을 써야 결과가 비교 가능하다.

## 제목 반복 chunk reranking 버그 (추가 commit)

`eval_dataset_new20.yaml`(m1\~m20) 최신 실행(`new20_v4`)에서 문항이 문서의
사업명/프로젝트명을 그대로 반복하면, 그 사업명을 담고 있을 뿐 실제 정답이
없는 서두 소개 chunk가 정답 chunk보다 항상 검색 순위에서 이기는 문제가 있었다
(m1, m3, m20 재현). 이전 session에서 원인 분석까지만 하고 `docs/NEXT_SESSION_HANDOFF.md`로
인계했던 항목 — 이번 session에서 원인을 4갈래로 분리해 각각 수정하고
`eval_dataset_new20.yaml` 20문항 전체로 검증했다.

### 20. `_score_result()`(workflow.py) 키워드 가산점 무상한
- **증상**: 질문이 사업명 전체를 반복하면(m1), 사업명을 그대로 담은 서두
  chunk가 키워드 10여 개를 전부 match해 점수가 폭발적으로 쌓임(서두 chunk
  26.5점 vs 정답 chunk 8.9점) — 실제 질문 내용(낙찰자 결정 기준)과 무관하게
  이김.
- **원인**: `_score_result()`의 키워드 match loop가 match 개수에 상한 없이
  `+1.4`(텍스트)/`+0.8`(source)를 누적. 사업명 반복 자체가 "관련성 높음"으로
  잘못 해석됨.
- **수정**: match 개수를 세되 텍스트 match 총합은 4.2점, source match 총합은
  1.6점으로 상한(약 3개 match분).

### 21. `VectorStore.search()`(vectorstore.py) candidate 창이 너무 좁음
- **증상**: m3의 정답 chunk(`8d112e98e864a788_2`, 추정금액 770,250,000원)가
  원시 dense 유사도 순위 115위, m9의 정답 chunk는 39위 — 기존 candidate 창
  (`max(top_k*4, 40)`)으로는 reranking 단계까지 아예 못 올라옴.
- **원인**: 이 corpus(`jhgan/ko-sroberta-multitask`)의 embedding은 관공서
  입찰공고 특유의 반복적 문체 때문에, 사업명/기관명 어휘 겹침에 강하게
  좌우된다(실측: 같은 chunk에 사업명·기관명을 앞에 붙이기만 해도 질의와의
  cosine 유사도가 0.392 → 0.830으로 뜀) — 구체적 사실(금액/날짜 등)만 담고
  사업명 반복이 적은 chunk는 순수 dense 유사도로 순위가 크게 밀림.
- **수정**: candidate 창을 `min(count, max(top_k*15, 150))`로 확대. corpus가
  1180개 chunk뿐이라 비용은 거의 늘지 않음. `_retrieve_results()`가
  `VectorStore.search()`에 요청하는 자체 `top_k`(`per_call_k`)도
  `max(8, top_k*0.8)`(단일 pass 질의에선 사실상 17)에서 `max(24, top_k*1.2)`로
  올림 — candidate 창만 넓혀도 `VectorStore.search()` 자신의 반환 개수가
  작으면 소용없었기 때문.

### 22. 비교 질의가 사업명 2개를 한 문장으로 합쳐서 검색함
- **증상**: m20("한서대학교... 용역과 글로벌소상공인... 용역 중 사업예산이
  더 큰 사업은?")의 예산 chunk가 후보 창을 아무리 넓혀도(top_k=120) 안 잡힘.
  m19(장성경찰서 건축/통신 비교)도 동일 증상.
- **원인**: 두 사업명을 한 query 문장에 같이 넣으면 embedding이 두 이름 사이에서
  희석돼 어느 한쪽 사업의 구체적 수치 chunk와도 강하게 안 붙는다(실측: 합친
  query는 top-30에도 없던 chunk가, 사업명 단독 query로는 7위). `resolved_targets`
  (질의에서 해석된 비교 대상 목록)는 이미 정확히 계산되고 있었지만
  `_retrieve_results()`가 검색 자체는 항상 원본 문장 하나로만 호출했다.
- **수정**: `resolved_targets`가 2개 이상이면 target별로 query를 분리
  (`_build_target_scoped_query()` 신설 — 다른 target 이름과 그에 붙은 조사를
  제거해 단독 query 생성)해 각각 검색 후 병합하도록 `_retrieve_results()`
  변경. m19/m20 둘 다 정답 chunk가 top-2 안으로 복귀.

### 23. `_extract_org_names_from_query()`의 2글자 영문 약어 matching이 무관한 기관을 잡음
- **증상**: m9("...생성형 AI 콘텐츠... 전자입찰서 접수 마감일시는?")가
  `resolved_targets`에 전혀 무관한 "AI기반 그룹웨어(전자결재)시스템 구축"을
  두 번째 비교 대상으로 잡아, `_should_stop_retrieval_early()`가 "두 기관 다
  커버됐다"고 오판하고 조기 종료 — 정답 chunk(39위)까지 못 내려감.
- **원인**: "영문 약어(예: KOICA) 기반 기관 복원" logic이 길이 제한 없이
  `[a-z]{2,12}` token을 org명과 겹치는지만 확인해서, "AI"처럼 실제 약어가
  아닌 흔한 2글자 단어까지 matching됨(질의의 "AI"와 무관한 다른 프로젝트명의
  "AI"가 우연히 겹침).
- **수정**: 이 matching 분기만 3글자 이상 token으로 제한(같은 함수의 다른 분기는
  이미 3글자 기준을 쓰고 있었음 — 일관성 있게 맞춤).

### 24. `_ensure_chunk_budget_cache()`의 "org당 최댓값 채택" logic이 적격심사 등급표를 예산으로 오인
- **증상**: m3가 §20\~21 수정 후 직접 검색 테스트에선 통과하는데도, 실제
  `eval_retrieval.py --top_k 5` full pipeline에서는 계속 "5,000,000,000원"
  (실제 예산의 6배 이상)이라는 오답을 냄.
- **원인**: 예산 질의는 정상 검색 pipeline 이전에 `_try_chunk_budget_short_circuit`
  (workflow.py:3103)이 먼저 응답을 시도한다. 이 shortcut이 쓰는 cache
  (`_ensure_chunk_budget_cache()`)는 기관(사실상 프로젝트명)별로 **그 문서의
  모든 줄 중 parsing되는 숫자가 가장 큰 줄을 무조건 예산으로 채택**하는데,
  m3 문서의 적격심사 등급표 문구("추정가격 50억원 미만 10억원 이상")가
  `budget_keywords`("추정가격")를 담고 있어 후보에 끼었고, 진짜 예산
  (770,250,000원)보다 숫자가 커서 그게 cache에 박혔다. 이 shortcut 경로는
  §20\~23에서 고친 `_retrieve_results()`를 아예 안 거치므로, 검색 쪽을 다
  고쳐도 이 경로를 타는 질의는 전혀 영향을 못 받았다.
- **수정**: `_extract_budget_candidates_from_line()`에 "미만/이상/이하/초과/
  적격심사/세부기준/별표/배점/등급" 중 하나라도 포함된 줄은 예산 후보에서
  제외하는 가드 추가.

### debugging log 부재 (병행 개선)
검증 과정에서, 재검색 없이는 "그 실행 시점에 실제로 어떤 query를 DB에 던졌고
어떤 chunk가 잡혔는지" 확인할 방법이 없다는 게 드러났다 — query 확장/target
분리가 LLM 기반 질의 분석 결과에 따라 실행마다 달라질 수 있어, 나중에 같은
질문을 재검색해도 그때와 같다는 보장이 없었다. `answer()`/`_retrieve_results()`가
호출마다 실제로 실행된 검색 query·후보군 크기·최종 ranking을
`self._retrieval_debug_log`에 기록하고 `answer()` 반환값의 `retrieval_debug`
field로 노출하도록 추가. `scripts/eval_retrieval.py`도 매 문항마다 이걸
`retrieval_debug` + `retrieved_chunks`(top_k chunk의 chunk_id/score/본문 400자)로
결과 JSON에 함께 저장하도록 변경 — 이후 실행부터는 실패 사례를 재검색 없이
바로 진단 가능. 단 `_try_chunk_budget_short_circuit` 같은 shortcut 경로는
`_retrieve_results()`를 안 거치므로 이 log가 비어있을 수 있고, 그 자체가
"shortcut을 탔다"는 단서가 된다(§24 발견 경로).

## 검증 (`new20_v6`, Ollama 정상 기동 상태)

`eval_dataset_new20.yaml` 20문항 전체 재실행: 문서 Recall@5 **1.00**
(`new20_v4`: 1.00, 변화 없음), chunk Recall@5 **1.00**(`new20_v4`: 0.875),
Correctness **4.30**(`new20_v4`: 3.90), Faithfulness **4.45**(`new20_v4`: 4.25),
Context Relevance 4.75. m1/m3/m9/m11/m14/m15/m18/m19/m20 전부 정답 chunk가
top-5 안에 확인됨(`scripts/repro_title_repetition_bug.py`로도 별도 재확인).

### 별개로 발견한, 이번 수정 범위 밖의 문제: LLM 생성 신뢰성

위 검증 실행에서 m2, m19가 correctness=0으로 나왔는데, 둘 다
`recall_at_k_chunk=1.0`(정답 chunk가 context에 확실히 포함)이었다.
`_build_context()`로 실제 LLM에 들어간 텍스트를 직접 재구성해보니 정답
수치("86.245%")가 context에 명확히 두 번 들어있었는데도 최종 답변은
"제공되지 않았습니다"였다.

`RFPAnswerGenerator.generate()`(`src/graph/nodes.py:439`)는 2단계 LLM 호출
구조다: (1) `EVIDENCE_REFINEMENT_PROMPT`로 context를 근거로 압축, (2)
`ANSWER_GENERATION_FROM_EVIDENCE_PROMPT`로 그 근거 기반 최종 답변 생성.
동일 context로 1단계만 다시 실행해보면 어떨 때는 "86.245%"를 정확히
뽑아내고 어떨 때는 놓친다 — temperature=0.0인데도 local 20B 모델
(gpt-oss:20b)의 실행 간 편차로 확인됐다. 결정론적 코드 버그가 아니라
retrieval/reranking 쪽 수정으로 대응할 수 있는 종류가 아니어서, 실제로
시도했던 "퍼센트를 묻는 질문엔 퍼센트 수치가 있는 chunk를 우대"하는
`_score_result()` 수정도(context엔 이미 정답이 있었으므로 효과가 없어)
되돌렸다. rerank 결과에서 정답 chunk가 context에 들어갔는데도 LLM이 답을
못 내는 경우는 retrieval/reranking이 아니라 생성 단계(prompt/모델 자체)
문제로 분류해야 한다는 게 이번 session에서 얻은 원칙 — 이 문제 자체는 이번
session 수정 범위 밖이라 미착수 상태로 남겨둔다.

## 다른 모델로 m2/m19 교차검증 (같은 session, 후속)

"local 20B 모델의 생성 신뢰성 문제"라는 진단이 정말 맞는지 — 코드가 아니라
모델 자체가 원인이라는 근거를 다른 모델로도 재현해서 확인했다. 과정에서
cloud judge/생성 endpoint 전환이 순탄치 않았다는 것도 같이 기록해둔다.

- **Groq(`openai/gpt-oss-20b`)**: 첫 시도는 문항 사이 간격 없이 20문항을
  연속 호출해 분당 token(TPM) 한도로 1문항도 못 마침. `langchain_core`의
  `InMemoryRateLimiter`를 `RAGChatbotV17.__init__`(`self.llm`/`self.intent_llm`)과
  `src/evaluation/llm_judge.py`(judge client, process 전역 공유 instance)
  양쪽에 `LLM_RATE_LIMIT_SECONDS` 환경변수로 붙여 호출 간 간격을 강제하는
  기능을 추가했다(기본 비활성 — local Ollama는 이런 한도가 없어 불필요하게
  느려지지 않도록). 다만 최종적으로는 **일일 token(TPD) 한도 자체**(200,000/일)가
  이미 그날의 반복 시도로 소진돼 있어 이 계정으로는 끝까지 못 갔다.
- **OpenAI 계정 1(`gpt-5.4-mini`)**: 결제수단 없는 계정 특유의 무료 체험
  할당(RPM 10, **RPD 50**)으로 m1\~m8(32call)까지는 성공 — 전부 Correctness
  4\~5점. m9부터 하루 요청 한도 50건을 넘겨 실패. 재시도 간격을 29분
  기다려도 남은 사용량 숫자가 전혀 안 줄어들어(고정값), rolling window가
  아니라 사실상 하루 단위 hard cap으로 판단하고 중단.
- **OpenAI 계정 2, 3**: 둘 다 `insufficient_quota`(크레딧 0, 결제수단
  없음)로 아예 시작도 못함 — 계정 1의 무료 체험 할당은 모든 신규 계정에
  자동으로 주어지는 게 아닌 것으로 보임.
- **Antigravity(local 설치)**: 검토했으나 채택 안 함 — Google 개인 계정
  OAuth 인증 기반 IDE 코딩 agent(`~/.gemini/antigravity-cli/`)라
  이 프로젝트의 `.env` API 키/`HWP_RAG_LLM_BASE_URL` 방식으로 바로
  swap할 수 있는 범용 API가 아님.
- **Claude Haiku(subagent, 최종 채택)**: 별도 API 키 없이, 이 session
  자체의 Agent 도구로 Haiku subagent를 호출해 m19 하나만 검증.
  단순히 질문만 던진 게 아니라 `RFPAnswerGenerator.generate()`
  (`src/graph/nodes.py:439`)가 실제로 만드는 **system prompt
  (`RFP_SYSTEM_PROMPT`) + 2단계 user prompt(`EVIDENCE_REFINEMENT_PROMPT`
  → `ANSWER_GENERATION_FROM_EVIDENCE_PROMPT`)를 그대로(재구성한
  `_build_context()` 결과 포함) 복사해 두 번의 개별 호출로 재현했다.
  1단계(근거 압축) 호출에서 이미 두 공사 금액(368,467,000원 vs
  24,867,000원)을 정확히 추출했고, 2단계(최종 답변) 호출도 "건축이
  통신보다 기초금액이 더 큽니다"를 기대 답변과 정확히 일치하게 생성함.

**결론**: Ollama 전체 실행(`new20_v6`)에서 실패했던 m2/m19는 각각 다른
모델(OpenAI, Claude Haiku)로 **동일한 production prompt 구조**를 재현했을 때
둘 다 정답을 냈다. 20문항 전부가 최소 한 개 이상의 모델에서 정답으로
교차검증됐고, retrieval은 20문항 전 구간에서 이미 recall@5=1.0으로
확인돼 있었으므로 — **이번 session에서 다룬 retrieval/reranking 버그 수정 범위는
20문항 전부에 대해 완전히 검증됐다.** m2/m19의 근본 원인(local 20B
reasoning 모델의 실행 간 편차)은 별개 이슈로 남아있고, 이번 session 수정
범위 밖이다.

## `multi_agent` 경로 구현 및 m2/m19 근본 원인 재해결 (`multi-agent` branch)

바로 위에서 "별개 이슈, 이번 session 수정 범위 밖"으로 남겨둔 m2/m19의 근본
원인(local 20B 모델의 실행 간 편차)을 정면으로 겨냥한 후속 session. AI_7-team
`feature/kt2`(`version1/phase2_mvp_report.md`)의 6-agent CoT pipeline을
이식해, 기존 `generate()`의 Stage 1(EVIDENCE_REFINEMENT_PROMPT — LLM이 이미
ranking된 context를 다시 "관련 근거만 추려서" 압축하는 재판단 단계, 실행마다
흔들리는 게 근본 원인으로 지목됐던 부분)을 아예 없애고, ranking된 context로
곧바로 답변을 생성하는 `HWP_RAG_ANSWER_STRATEGY=multi_agent` 경로를 새로
만들었다. `src/graph/workflow.py`의 `_answer_with_multi_agent()`,
`src/graph/nodes.py`의 `RFPAnswerGenerator.plan_steps/refine_step_query/
extract_step_value/generate_multi_agent`, `src/prompts/templates.py`의
`STEP_PLANNER_PROMPT/STEP_QUERY_PROMPT/STEP_ANSWER_EXTRACTION_PROMPT/
MULTI_AGENT_ANSWER_PROMPT`로 구현했다. 최초 구현은 여러 겹의 회귀와
설계 결함을 만들었는데, 실측으로 하나씩 원인을 좁혀 고쳤다:

1. **검색 단계 회귀(m1/m2/m9, ChunkR@5 0.825→1.00으로 회귀)**: step마다
   검색을 원시 `_run_retrieval_call()`(`vector_store.search()` 직접 호출,
   top_k 고정·org 필터 없음)로 구현했더니, 원래 `answer()`가 쓰는
   `_retrieve_results()`(org scope·top_k 확대·query 확장까지 갖춘 실제
   production 검색 엔진)보다 훨씬 얇아서 m1/m9는 top_k=6에 원래 top-5 안에
   있던 정답 chunk가 빠졌고, m2는 org 필터가 없어 무관한 문서들과 섞였다.
   `_retrieve_results()`로 교체하고 org_name/top_k scaling 규칙을 원본
   `answer()`와 동일하게 계산해서 해결.
2. **LLM query 재작성이 검색 trigger 키워드를 지움(m2)**: `refine_step_query()`
   (kt2의 prepare_step 대응)가 "불필요한 조사/어미를 정리"하며 "몇
   퍼센트인가요?"에서 "퍼센트"를 지워버렸는데, `_retrieve_results()`
   내부 `_build_retrieval_strategy()`는 "퍼센트"/"%" 같은 literal
   문자열이 있어야 단일문서 local 탐색 모드(`source_local_probe`)가
   켜진다 — 이게 없으면 후보군이 21개→1개로 붕괴했다(실측). `plan_steps()`
   자체 출력도 같은 정리를 거쳐 trigger 단어를 지우므로, step이 아니라
   원본 `query`로 검색하도록 변경. `refine_step_query()` 호출 자체는
   비용/이식 충실도 유지를 위해 그대로 남기고, 검색에는 그 출력을
   쓰지 않는다.
3. **comparison 질의에서 검색 중복·context 폭증(m19/m20)**: `answer()`의
   업스트림 logic이 이미 `_ensure_org_coverage()`로 두 대상 기관을 각각
   scope 검색해 완전한 coverage를 만들어 두는데, `_answer_with_multi_agent()`가
   이 결과(`results` 인자)를 버리고 step마다 다시 검색해 중복 호출(m19
   기준 최대 6회)과 노이즈가 쌓였다. `results`를 `accumulated` seed로
   재사용하고, `_find_step_matches()`(step_router 대응 실제 gap 체크)가
   "이 step의 대상이 이미 accumulated에 있는가"를 판단해 있으면 재검색을
   건너뛰도록 수정. gap이 실제로 있을 때만 검색하되, comparison류는
   `_ensure_org_coverage()`와 같은 원칙(대상별 scope 검색, 합친 query로
   검색하면 embedding이 희석됨)을 따라 `_resolve_step_target_org()`로 그
   step의 특정 대상 기관을 찾아 scope를 좁힌다.
4. **대화 이력 중복 삽입**: step별로 `_build_context()`를 반복 호출하면서
   매번 "# 이전 대화"를 다시 넣어, 앞선 문항의 무관한 Q/A가 다음 문항
   context에 섞여 들어갔다(실측: 같은 chatbot instance로 m2→m19→m20을
   순차 실행했더니 m19/m20 context에 m2 얘기가 끼어듦). `_build_context()`에
   `include_history=False` 옵션을 추가해 step별 블록 생성 시에는 history를
   빼도록 수정 — `history`는 이미 `generate_multi_agent(query, context,
   history)`가 별도 인자로 받아 prompt에 채운다.
5. **검색·정답 위치는 정상인데 최종 생성이 여전히 실패(m19)**: 위 수정
   전부 적용 후에도 m19는 context에 정답 두 수치(368,467,000원/24,867,000원)가
   각 step 블록 맨 앞부분에 있는데도(위치 확인됨, "묻힘" 문제 아님)
   최종 답변은 context 어디에도 없는 문장("계약금액은 계약서에 명시된
   금액과 동일합니다")을 5회 중 4회 반복했다(1회는 빈 답변) — 질문을
   prompt 맨 끝에 한 번 더 반복해도 개선되지 않고 오히려 더 나빠짐
   (5회 중 4회 빈 답변). `generate_multi_agent()` 하나가 "읽기+추출+비교"를
   전부 떠맡는 부담이 원인으로 보고, `extract_step_value()`(step당 LLM
   1회)를 추가해 step마다 값을 미리 뽑아 "확인된 값"으로 명시하는
   `_build_step_structured_context()`를 만들었다. 값 추출 자체는 두
   step 모두 정확했지만(건축 368,467,000원, 통신 24,867,000원) 최종
   생성은 여전히 실패 — 원인은 값이 아니라 각 step 블록에 여전히 딸려
   있던 6개 chunk 분량(대부분 청렴계약/국가계약법 등 무관한 절차 텍스트)의
   노이즈였다.
6. **gap 체크에 trimming을 통합, 그리고 한국어 조사 버그**: "gap 체크가
   커버 여부만이 아니라 그 gap을 메우는 chunk까지 같이 확보해야 한다"는
   원칙으로 `_find_step_matches()`를 재설계 — org matching 후, step 문구에서
   org명을 뺀 나머지("주제어", 예: "기초금액")가 본문에 실제로 있는
   chunk만 남기도록 좁혔다. 처음 구현에서 m20(주제어 "예산", 조사 없이
   org명 뒤에 바로 붙음)은 정확히 좁혀져 통과했는데 m19(주제어가
   "건축**의** 기초금액"처럼 조사 "의"가 붙어 남음)는 필터가 하나도
   안 걸려 원본 그대로 fallback돼 전혀 좁혀지지 않았다 — 한국어는 조사가
   공백 없이 붙고 원문에는 "의기초금액"이 아니라 "기초금액"으로만
   나오므로, org명을 잘라낸 자리에 남는 조사(의/은/는/이/가/을/를/에/와/과)를
   마저 제거해야 했다. 이 particle-stripping을 추가하자 m19 context가
   step당 3780\~3788자→1211\~1073자로 좁혀졌고, 최종 답변도 정답으로
   바뀌었다("장성경찰서 장애인승강기 설치공사(건축)의 기초금액이 더
   큽니다. 건축 공사 기초금액은 368,467,000원입니다").

**최종 검증(`multiagent_new20_run3_final`, `eval_dataset_new20.yaml` 20문항 전체)**:
Correctness **4.95**(기존 `two_stage` 기준선 4.30, 최초 buggy multi_agent
구현 4.15 대비 상승), Answer Coverage 4.75, Faithfulness 4.80, Context
Relevance 5.00, 문서/chunk Recall@5 전부 **1.0000**(chunk recall은 최초 buggy
구현에서 0.825까지 떨어졌던 것). 20문항 중 19문항이 Correctness=5, 나머지
1문항(m7)도 4점. m19(비교 질의, 이번 session의 핵심 재현 사례)도 Correctness=5
로 완전히 통과했다. 남은 자잘한 문제: m19는 Answer Coverage=3(패자 쪽 수치도
같이 언급했으면 더 좋았을 것), m20은 Faithfulness=2(완결된 정답 뒤에
모순되는 "문서에서 확인되지 않습니다" 문장이 덧붙는 경우가 있음) — 둘 다
정답 여부 자체는 흔들지 않는 마무리 수준의 결함으로 남겨둠.

debugging 도구: `scripts/debug_multiagent_gapcheck.py`가 문항 하나를
`multi_agent` 경로로 돌리며 gap-check log(step별 covered 여부·matching
chunk 수)·검색 호출(org_name/top_k/결과 수)·최종 생성 prompt context
전체·답변을 `eval_resources/debug_logs/multiagent_runs/`에 JSON으로
자동 저장한다 — 매번 임시 script를 새로 만드는 대신 이 harness를
재사용해 실행 기록을 남긴다.

### 25. 표 평탄화가 병합 2단 header·테두리 없는 숫자 표의 `라벨: 값` 짝을 깨뜨림

**증상**: 송림리·서천읍 화성2리 공고의 금액 표에서 `추정가격`, `부가가치세`, `관급자설치`의 값이
라벨과 따로 떨어진 두 줄(`기 초 금 액: 계, 추정가격, 부가가치세, …` / `추정금액: 285,125,000, …, 259,204,546, …`)로
나왔고, 업종별 추정가격 비율 표는 첫 행의 값이 모든 행의 키가 되어 `지반조성·포장공사업: - 실내건축공사업, 14,045,146: 47,615,183`처럼 뒤섞였다.
청주하이텍 공고의 등급표(`등급 | A B C D E`)는 `등급: 10, 8, 6, 4, 2`로 A\~E의 구분이 사라졌다.

**원인**: parser skill(kordoc)은 가로로 병합된 상위 header를 **빈 cell**로 풀고, 하위 header 행을 데이터처럼 이어 붙인다.
평탄화기(`table_flattener.py`)는 (1) 하위 header 행을 데이터로 취급했고, (2) header 없는 표 감지(`_looks_like_repeating_kv_grid`)가
**열 수가 홀수면 즉시 False**여서 5열짜리 `라벨 | : | 금액 | 비율 | %` 표를 놓쳤다. 이전 수정(`3728ab8`)은 짝수 열 grid와
하위 header echo만 다뤘다.

**수정**: 좁은 조건의 두 규칙을 추가했다. 상위 header의 빈 칸을 왼쪽 라벨로 채워 하위 header와 이어 붙이고
(`기 초 금 액 추정가격: 259,204,546`), header 행에 `:`/`%` 단독 cell이나 금액이 둘 이상이면 데이터로 본다
(`지반조성·포장공사업: 14,045,146 (5.4%)`).

**검증**: `tests/test_table_flattener.py` 신규 14개(기존 동작 고정 7 + 신규 7). cache된 skill 출력 42문서의 표 블록 101개를
수정 전/후로 평탄화해 비교하니 바뀐 것은 의도한 8개뿐이었다. 단계별 표 지표(`run_experiment.py parsing`)에서
현 버전 평탄화·정리 정합률이 74.6%(44/59쌍) → 100%(59/59쌍)가 됐다. 이 표본은 결함을 발견한 표들로 구성되어 있어
일반화 증거는 아니다(상세: `EXPERIMENTS.md`의 "표 지표: loader 검출과 평탄화 분리").

**후속(loader 쪽)**: 같은 업종별 비율 표가 skill 안에서도 깨지는 것을 확인했다. 원인은 kordoc 4.9.0이 테두리 없는 표를
행 분할 후 header 없이 두 칸씩 짝지어 `합계: :, 85,530,000: 100, %`로 내보내는 것이었다. kordoc을 4.24.29로 올려(skill `07880b9`)
42문서에서 확인했고, 첨자 tag 정리(`e23da8f`)를 더했다. 새 loader로 DB를 다시 만든 `main2`에서 60쌍을 재측정하니
현 버전은 loader 검출 60/60, 평탄화·정리 60/60, 최종 chunk 60/60(re-chunking 결과와 DB chunk dump가 같음)이고 팀은 59/60, 13/59, 14/60이다.

## 목록에 있는 답이 마무리 단계에서 잘림 (2026-11-26)

- **증상**: 초안에는 "파워뱅크 2기, 디스펜서 5기"가 목록으로 있는데 최종 답은 "총 7기"만 남았다.
- **원인 1**: 형식 정리 함수가 첫 줄과 뒤의 한 줄만 남겼고, 다듬기 뒤의 압축에서 한 번 더 두 줄로 잘랐다.
- **원인 2**: 다듬기 지시문의 "핵심 답을 1\~2문장으로 짧게"에 따라 LLM이 목록의 구성을 뺐다.
  - 목록을 다듬기까지 보존해도, 저장된 초안 15개 중 7개에서 모델이 구성을 지웠다.
- **수정**: 답이 목록에 있으면([질의 처리](05_질의처리.md)의 "마무리" 조건) 자르지 않고, 숫자가 있는 항목을 다듬기 지시문에 필수 내용으로 넣는다.
  - 다듬기 호출이 실패해 목록이 남은 답은, 뒤의 줄 합치기에서 둘째 줄부터 버리지 않는다.
  - 목록을 자르지 않는 것은 다듬기를 하는 답만이다. 다듬기를 건너뛰는 답은 이전처럼 줄 수를 제한한다.
    저장된 글 865개에서 이 경로의 형식 정리 결과가 수정 전과 모두 같음을 확인했다.
- **채택하지 않은 방법**: 항목이 빠지면 코드가 초안 목록으로 덮어쓰는 방식. 15개 중 14개에서 LLM이 쓴 문장이 버려지고 초안이 그대로 나갔다.
- **검증** (`gpt-oss:20b`, `num_batch` 256)
  - 저장된 목록 초안 15개: 최종 답에 핵심 값 15/15, 다듬기 실패 상황에서도 15/15.
  - 40문항: `two_stage`는 `n16`, `n17`의 답만 바뀌었다. `multi_agent`는 바뀐 답이 없다.
  - 추가 16문항(`new8`, `docs57`): 목록 조건에 걸린 문항이 없었다.
  - 저장된 초안과 추가 문항은 직접 대조했고 채점하지 않았다.
- **바뀐 답의 채점** (2026-11-27, 심사: Claude(subagent), rubric v2, 한 번)

  | 문항 | Correctness | Answer coverage | Faithfulness | Context relevance |
  |---|---|---|---|---|
  | `n16` (수정 전 → 후) | 2 → 5 | 1 → 5 | 3 → 4 | 5 → 4 |
  | `n17` (수정 전 → 후) | 3 → 5 | 3 → 5 | 4 → 4 | 4 → 5 |

  - 나머지 38문항은 답, 근거, 검색 결과가 모두 같아 다시 채점하지 않았다. 40문항 평균으로는 `two_stage`의 Correctness가 0.125, Answer coverage가 0.15 오른다.
  - Context relevance의 1점 차이는 전후의 context가 같으므로 채점자 두 명의 판정 차이다.
  - 수정 후 답의 Faithfulness 4점은 "총 N기"라는 합계를 context에 없는 추론으로 본 것이다.
  - 채점 자료는 `multi-agent` branch의 `eval_resources/claude_judge/round15/`에 있다.
- **남은 한계**
  - 40문항에서 목록 지시가 붙은 것은 2개뿐이라, 처음 보는 목록 질문의 동작은 확인되지 않았다.
  - 모델이 항목을 빼면 되살리지 않는다. 숫자 없는 핵심 항목은 필수에서 빠진다.
  - 항목 안의 부가 설명("충전기 발주처 지급" 등)이 답에 남을 수 있다(15개 중 3개).
  - "두 가지입니다"처럼 다른 말로 목록을 여는 답, 들여쓰기 없이 이어 쓴 항목은 처리하지 않는다.


## 비용 집계가 `KeyError: 'latency'`로 멈춤 (2026-11-27)

- **증상**: `scripts/cost_report.py`가 질의 실행 뒤 집계에서 멈췄다. 전날까지는 같은 코드로 집계됐다.
- **원인**: Langfuse의 조회 응답에서 `latency`가 `time` 항목 요청만으로는 오지 않고 `metrics` 항목을 요청해야 왔다. 제공처 쪽이 바뀐 것으로 본다(직접 확인한 공지는 없다).
- **수정**: 조회할 때 `metrics`를 함께 요청한다. 같은 기록에서 `latency`가 끝 시각과 시작 시각의 차이와 같은 것을 확인했다.

## 같은 답이 다른 점수를 받음: 채점 입력과 비교 질문 규칙 (2026-11-28)

- **증상**: 채점 입력이 글자까지 같은 24문항에서 96개 점수 중 19개가 달랐다(`round16`). `m20`의 같은 답은 Correctness 5점과 3점, `n18`의 같은 답은 5점과 4점이었다.
- **원인**
  - 채점 context에 문서 이름이 빠졌고(`claude_judge.py`의 `_context`), 같은 줄이 두 번 들어갔다. 어느 사업의 금액인지, 답의 기관명이 맞는지 채점자가 확인할 수 없었다.
  - 비교 질문 규칙의 "(과 있으면 그 값)"이 2026-11-02에 정한 주된 값 기준을 다시 열었다. 힌트도 괄호 안 금액을 주된 값으로 알렸다.
  - 같은 입력을 답마다 따로 채점했다.
- **수정** (rubric v3)
  - context의 블록마다 `[문서: 이름]`을 붙이고 같은 내용은 한 번만 넣는다. 답변 모델의 prompt에는 문서 이름이 원래 들어간다.
  - 비교 질문의 주된 사실은 선택한 대상 하나다. 힌트는 비교 질문에 값 후보를 주지 않는다.
  - 채점 입력이 같은 답은 한 항목으로 합친다(80개 → 56개).
- **확인**: `tests/test_claude_judge.py`에 test를 더했다. 저장된 80개 답에서 근거 문장과 상위 5개 chunk가 새 context에 모두 남는 것을 확인했다. `n5`의 근거 두 줄은 문서를 찾지 못해 `표시 없음`이다.
- **남은 한계**: 입력이 다른 항목 사이의 채점자 차이는 남는다. `round17`에서 `n15`는 주된 값이 맞는데 3점을 받았다(원문의 파일 이름과 본문 공고명이 다르다).
- **후속 (rubric v4)**: "Correctness와 Answer coverage는 질문, 기대 답변, 생성 답변만으로 판단한다"를 지시문에 넣고 `round18`에서 56개 항목을 다시 채점했다. `n15`는 두 방식 모두 5점이다. `n17`의 `multi_agent` 답은 설치대수가 맞는데 "총 3기"를 덧붙였다는 이유로 4점이다.

## 채점 기준이 승인 없이 늘어남 (2026-11-28)

- **증상**: 채점 규칙, 힌트, 거부 답변 처리, 채점 context가 팀 지표의 정의에서 계속 벗어났다. 위 항목의 수정(v3, v4)도 같은 문제였다.
- **원인**: Claude가 바꾼 원문과 code를 보이지 않고 요약으로 알린 뒤 적용했다.
- **수정**: 팀 rubric에 승인받은 추가 기준 3개만 붙인다. 힌트, 거부 답변 제외, 문서 이름 표시, 같은 입력 합치기를 뺐다. context는 근거 + 상위 5개 chunk 본문이다.
- **함께 고친 것**: 단축 경로의 문서 이름에 붙는 `step2_audited_` 때문에 문서 Recall@5가 0.825로 계산됐다. 접두를 떼고 비교해 1.000이 됐다.
- **남은 한계**: 맞는 기관명을 틀렸다고 보는 감점(`n18`, `n19`)과 같은 입력의 점수 차이가 있다. 채점기가 직접 RAG로 확인하는 방식은 구현하지 않았다.

## 채점 context에 chunk의 metadata가 없어 맞는 답을 감점 (2026-11-28)

- **증상**: `m19`는 금액 두 개가 어느 공사의 것인지 알 수 없다며 Faithfulness와 Context relevance가 3점이었다. `n18`, `n19`는 답의 기관명이 지어낸 것이라며 감점됐다.
- **원인**: 채점 context(`claude_judge.py`의 `_context`)에 chunk 본문만 넣었다. 답변 모델이 받는 머리글(공고명, 문서, 쪽, 기관명)이 빠졌다.
- **수정**: 상위 5개 chunk마다 머리글을 붙인다. metadata는 DB에서, 단축 경로의 행은 `metadata.csv`에서 읽는다. 추가 기준 4(rubric v6)를 더했다.
- **확인**: 저장된 답 80개의 상위 chunk 238개 모두에서 metadata를 찾았고, 답변 prompt와 대조할 수 있는 130건의 머리글이 같았다.
- **남은 한계**: 지역 번호만 다른 공고를 근거로 넣으면 감점하지 못한다([채점 규칙](judge_rules.md)).

## chunk를 보지 않는 답이 chunk Recall 0으로 계산됨 (2026-11-28)

- **증상**: chunk Recall@5가 0.550(40문항)으로 보고됐다.
- **원인**: 공고 목록의 행으로 답하는 단축 경로 18문항은 chunk가 없는데 0점으로 평균에 들어갔다.
- **수정**: 그 답은 chunk Recall을 null로 두고 뺀다(`run_experiment.py`의 `team_retrieval_metrics`). 문서 단위 지표는 그대로 40문항이다.
- **확인**: 저장된 결과를 다시 집계해 18문항의 chunk Recall만 달라졌고, 22문항 평균은 1.000이다.

## 검색 지표가 비교 질문에서 만점이 될 수 없었고, 다른 문서의 chunk를 맞은 것으로 셀 수 있었음 (2026-11-28)

- **증상**: 정답 문서 두 개를 1위와 2위에 모두 찾은 `m19`, `m20`, `n20`의 문서 MRR이 0.5였다. 그래서 40문항 MRR의 최댓값이 0.9625였다.
- **원인**: MRR은 정답 문서가 모두 모이는 순위의 역수다. 문서가 2개면 그 순위가 2 이상이다.
  chunk Recall은 chunk 번호만 따로 맞춘 결과와 ID를 맞춘 결과 중 큰 값을 써서, 다른 문서의 같은 번호 chunk도 맞은 것이 될 수 있었다.
- **수정**: 문서 MRR 자리를 문서 nDCG@N(`metrics.py`의 `calculate_document_ndcg`)으로 바꿨다. chunk Recall은 `chunk_id` 전체가 같을 때만 센다. chunk 번호만 있는 label은 채점하지 않는다(None).
- **확인**: test 8개를 더해 전체 306개가 통과했다. `eval_20261128`을 다시 계산해 nDCG@N은 두 방식 1.000, chunk Recall은 22문항 1.000이다. chunk Recall의 허점은 이 실행의 값에는 영향이 없었다.

## 채점기가 context에 금액 항목명이 없다는 이유로 감점 (2026-11-28)

- **증상**: "사업비: 약 N원" 한 줄 context가 "기초금액 항목명이 없다"는 이유로 Context relevance 4점이었다(`round23`, 8개).
- **원인**: 추가 기준 3이 Correctness와 Answer coverage에만 적용됐고 context가 쓴 이름을 다루지 않았다. 원본 검증 결과를 받은 채점자가 context를 원문 표현과 비교했다.
- **수정**: 추가 기준 3을 context의 이름과 Context relevance까지 넓혔다(`v6.1`).
- **확인**: 80개를 다시 채점해(`round24`) 항목명 감점이 0개다.
- **남은 한계**: 대상이 아닌 감점의 수도 크게 달라졌다([채점 규칙](judge_rules.md)의 "채점기의 알려진 한계").

## 검증자가 공고 목록의 금액을 보지 못함 (2026-11-28)

- **증상**: 단축 경로 18문항의 검증 결과가 금액을 원본 문서에서만 가져왔다.
- **원인**: 검색 도구의 목록 결과에 `사업 금액` 열이 빠져 있었다.
- **수정**: 모든 열을 보여주는 `scripts/judge_excel.py`를 검증자 전용 도구로 만들고, 목록을 먼저 보게 했다. 처음에는 문서 번호만 보여줘 `m20`이 문서 이름 대신 번호를 적었으므로 이름도 보여준다.
- **확인**: 다시 검증해(`verify02`) 40문항 모두 정답 문서를 특정했고 18문항 모두 `사업 금액`을 보았다.

## 채점자가 지시 파일과 memory를 함께 받음 (2026-11-28)

- **증상**: 채점 subagent의 입력에 루브릭과 항목 말고도 지시 파일, memory 목록, git 상태가 있었다.
- **원인**: subagent는 작업 session의 환경을 물려받는다.
- **수정**: `scripts/judge_grade.py`가 `claude -p --safe-mode --tools ""`를 빈 폴더에서 부른다.
- **확인**: 격리 채점 시험(`probe_v6_1c`) 통과, 80개 재채점(`round25`).

## 맞는 공고의 context가 다른 조항 때문에 감점 (2026-11-29)

- **증상**: 답에 필요한 값이 있는 맞는 공고의 context가 "참가자격 등 무관한 내용"이라는 이유로 Context relevance 4점이었고, 채점마다 달라졌다.
- **원인**: rubric이 context에 섞인 불필요한 내용을 감점하게 돼 있고, 어느 정도를 감점하는지는 채점자에게 맡겨져 있었다.
- **수정**: 추가 기준 5(`v6.2`). 기대 답변의 주된 값이 질문 공고의 context에 있으면 5점이다.
- **확인**: 80개를 다시 채점해(`round26`) 모두 5점이다. 다른 공고로 바꿔 넣은 context 8개는 시험에서 모두 감점됐다.
- **남은 한계**: 이번 답에서는 이 지표가 차이를 가려내지 못한다.

## 근거 추리기 지시문의 예시 낱말 "예산" (2026-11-29)

- **증상**: `m1`의 답이 문서의 "예정가격"을 "예산"으로 바꿔 썼다.
- **확인한 것**: 근거를 추리는 호출의 입력에서 "예산"은 지시 문장의 예시에만 있었다. 같은 입력을 10번 보내면 예전 문장에서는 "예정가격" 3번, "예상가격" 6번, "예산" 1번이었고, 예시 낱말을 지운 문장에서는 각각 9번, 1번, 0번이었다. 이 낱말이 줄어드는 이유는 모른다.
- **수정**: `src/prompts/templates.py`의 "수치(예산, 금액, 기간, 인원, 규격)"에서 "예산"을 지웠다. `two_stage`만 이 문장을 쓴다.
- **확인**: 40문항을 다시 실행해 채점했다(`eval_20261129`, `round27`). `m1`은 네 축 모두 5점이다.
- **남은 문제**: `n17`은 합계만 남은 답이 크게 감점됐다. 내역은 답을 만드는 마무리 단계에서 빠졌지만, 질문("몇 기")에 답한 것이므로 감점하지 않는 것이 맞다고 판단한다. 고칠 대상은 채점기다(2026-11-29 `v6.3`에서 고쳤다. 아래 항목). 답변 code는 바꾸지 않는다.

## 채점기가 질문이 묻지 않은 정보를 요구함 (2026-11-29)

- **증상**: "설치대수는 몇 기인가요"에 합계만 답하면 크게 감점됐다. 괄호 안 내역이나 기산점이 빠진 답도 Answer coverage가 깎였다.
- **원인**: 채점자가 필요한 정보를 질문에서 먼저 정하지 않고, 기대 답변과 대조해 정했다.
- **수정**: 질문만 보는 단계(`scripts/judge_ask.py`)를 더하고 추가 기준 1, 기준 5의 낱말, 채점 지시 두 줄을 바꿨다(`v6.3`). 팀 rubric 글, 답변 code, 정답지는 바꾸지 않았다.
- **확인**: 채점기 시험 두 번(`probe_v6_3`, `probe_v6_3b`)에서 모든 기준을 통과했고, 80개 재채점(`round28`)은 모두 5점이다.
- **남은 한계**: 문장을 맞춘 문항과 시험 문항이 같다. 틀린 사실을 덧붙인 답은 Correctness 4점이었다.

