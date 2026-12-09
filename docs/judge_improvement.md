# 채점기 개선 기록 (rubric v2 \~ v6)

> **기록 문서다.** 여기의 점수와 측정값은 적힌 실행과 버전 시점의 값이고 현재 값이 아니다.</br>
    현재 점수와 비용은 [07 결과](07_결과.md)의 "현재 결과" 한 곳에만 있다.

채점은 1.1에서 이미 gpt-oss에서 Claude subagent로 바꿨다. 이 문서는 그 다음 문제, 곧 **같은 답변이 라운드마다 다르게 채점되는 문제**와 그것을 줄이려고 만든 rubric v2를 정리한다. 모든 수치는 Claude subagent(Opus)가 채점한 값이고 40문항 평가셋(`eval_dataset_new20`, `eval_dataset_new20_v2`)에서 나왔다.

## 검색 지표 (2026-11-28)

code로 계산하는 지표의 변경이다. LLM 채점 기준과 점수는 바꾸지 않았다. 바꾸기 전과 후의 code를 보이고 승인받았다.

| 지표 | 전 | 후 |
|---|---|---|
| 문서 순위 지표 | MRR: 정답 문서가 모두 모이는 chunk 순위의 역수 | nDCG@N: 상위 N개 문서의 순위 가중 점수 |
| chunk Recall | chunk 번호만 맞춘 결과와 ID를 맞춘 결과 중 큰 값 | `chunk_id`(문서 ID와 chunk 번호) 전체가 같아야 인정 |

- `eval_20261128`을 같은 답과 채점 cache로 다시 계산했다. MRR 0.9625 자리의 nDCG@N은 두 방식 1.000이고, chunk Recall은 22문항 1.000 그대로다.
- nDCG@N은 정답 문서가 1개인 문항에서 2위 이하를 0으로 본다. MRR은 2위에 0.5를 줬다.

## 원본 검증 (2026-11-28)

**왜**

- 이름 차이 감점은 채점자가 원본 문서를 확인하지 않고 질문과 답, 발췌만 견줘서 났다. 기준 문장을 늘리는 대신 채점 방식을 바꾸기로 했다.

**무엇을**

- 검증자가 질문만 받고 원본 문서를 검색해 대상 공고와 답을 찾는다. 채점자는 그 결과를 함께 받는다. 기준(v6)은 바꾸지 않았다. 방식과 지시문은 [채점기 규칙](judge_rules.md)의 "원본 검증"에 있다.
- `eval_20261128`의 80개 답을 같은 입력에 검증 결과만 붙여 다시 채점했다(`round23`).

**생성한 답의 점수** (심사: Claude(subagent))

| 회차 | 방식 | Correctness | Answer coverage | Faithfulness | Context relevance |
|---|---|---|---|---|---|
| `round22`(검증 없음) | `two_stage` | 4.950 | 4.775 | 4.950 | 4.675 |
| `round23`(원본 검증) | `two_stage` | 4.925 | 4.800 | 4.950 | 4.500 |
| `round22`(검증 없음) | `multi_agent` | 4.950 | 4.775 | 4.950 | 4.725 |
| `round23`(원본 검증) | `multi_agent` | 4.975 | 4.825 | 4.950 | 4.650 |

- 320개 점수 중 23개가 바뀌었다(Correctness 2, Answer coverage 9, Faithfulness 0, Context relevance 12). 채점 회차의 편차가 섞여 있다.
- 근거를 바꿔 넣은 시험에서는 지역 번호만 다른 공고를 새로 걸러냈다.
- 실제 채점에서는 한 줄 context(단축 경로)의 Context relevance 감점이 2개에서 13개로 늘었다. 자세한 내용은 [채점기 규칙](judge_rules.md)의 "채점기의 알려진 한계"에 있다.

## v6.1 (2026-11-28): 금액 항목명이 없다는 감점

**왜**

- `round23`에서 한 줄 context(단축 경로)의 Context relevance 4점이 13개였고, 8개는 "기초금액 같은 항목명이 없다"는 이유였다.
- 금액 이름 차이를 인정하는 추가 기준 3이 Correctness와 Answer coverage에만 적용되고, context가 쓴 이름은 다루지 않았다. `v5`를 정리하면서 좁아진 것이다.

**무엇을** (원문을 보이고 승인받았다)

```diff
- 3. 질문이 묻는 금액의 이름과 답변이 쓴 이름이 달라도(예: 기초금액을 사업비로)
-    값이 같으면 Correctness와 Answer coverage를 깎지 않는다.
+ 3. 질문이 묻는 금액의 이름과 답변이나 context가 쓴 이름이 달라도(예: 기초금액을 사업비로)
+    값이 같으면 Correctness, Answer coverage, Context relevance를 깎지 않는다.
```

- 금액 내역(추정가격, 부가세)이 context에 없다는 감점은 상세 정보의 유무이므로 타당한 것으로 본다(사용자 판단).
- 채점기 시험(`probe_v6_1`) 뒤 80개를 다시 채점했다(`round24`).

**생성한 답의 점수** (심사: Claude(subagent))

| 회차 | 방식 | Correctness | Answer coverage | Faithfulness | Context relevance |
|---|---|---|---|---|---|
| `round23`(v6) | `two_stage` | 4.925 | 4.800 | 4.950 | 4.500 |
| `round24`(v6.1) | `two_stage` | 4.950 | 4.800 | 4.950 | 4.800 |
| `round23`(v6) | `multi_agent` | 4.975 | 4.825 | 4.950 | 4.650 |
| `round24`(v6.1) | `multi_agent` | 4.975 | 4.850 | 4.950 | 4.900 |

- 항목명 감점은 8개에서 0개가 됐다. 단축 경로의 Context relevance 4점은 13개에서 5개다.
- 검색한 chunk의 4점도 21개에서 7개로 줄었다. 바꾼 기준의 대상이 아니며 원인은 가리지 못했다.

## 엑셀 우선 검증, 검증 지시 문장, 격리 채점 (2026-11-28)

**왜**

- 검증자의 목록 검색 결과에 `사업 금액` 열이 빠져, 답변과 달리 원본 문서만 보고 금액을 확인했다.
- 검증 결과를 "다르게 표현된 같은 내용"을 인정하는 데 쓰라는 말이 채점 지시문에 없었다.
- 채점 subagent가 지시 파일과 memory 목록을 함께 받아, 작업 중에 적은 판단이 점수에 섞일 수 있었다.

**무엇을** (원문과 code를 보이고 승인받았다)

- 검증자 전용 도구 `scripts/judge_excel.py`: 공고 목록의 모든 열을 먼저 본다.
- 채점 지시문에 한 줄 추가: "생성 답이나 context가 기대 답변과 다르게 표현돼도, 검증 결과의 값이나 원문 구절로 같은 내용임이 확인되면 맞은 것으로 본다."
- 격리 채점 `scripts/judge_grade.py`.

**생성한 답의 점수** (`round25`는 심사: Claude(격리 호출), `round24`는 Claude(subagent))

| 회차 | 방식 | Correctness | Answer coverage | Faithfulness | Context relevance |
|---|---|---|---|---|---|
| `round24` | `two_stage` | 4.950 | 4.800 | 4.950 | 4.800 |
| `round25` | `two_stage` | 4.925 | 4.700 | 4.950 | 4.675 |
| `round24` | `multi_agent` | 4.975 | 4.850 | 4.950 | 4.900 |
| `round25` | `multi_agent` | 4.950 | 4.825 | 4.950 | 4.775 |

- 320개 점수 중 41개가 바뀌었다(Correctness 2, Answer coverage 15, Faithfulness 0, Context relevance 24).
- 시험은 통과했지만, 감점돼도 안 돼도 되는 유형의 점수가 채점마다 달라진다([채점 규칙](judge_rules.md)의 "채점기의 알려진 한계").

## v6.2 (2026-11-29): Context relevance의 방향

**왜**

- `round25`에서 맞는 공고의 context에 다른 조항이 섞였다는 감점이 났고, 같은 입력의 점수가 회차마다 달라졌다.
- 지표의 방향을 "chunk가 답에 얼마나 필요한가"에서 "필요한 내용이 chunk에 있는가"로 바꾸기로 했다.

**무엇을** (문장을 보고 승인받았다)

```text
5. Context relevance는 기대 답변에서 context 방향으로 판단한다.
   질문의 공고(검증 결과의 공고)에서 온 context에 기대 답변의 주된 값(괄호 밖의 값과 사실)이 있으면 5점이고,
   함께 있는 다른 내용은 깎지 않는다. 확인되지 않는 정도에 따라 깎는다.
   다른 공고의 context는 값이 같아도 인정하지 않는다.
```

- 채점기 시험(`probe_v6_2`)의 네 기준을 통과한 뒤 80개를 다시 채점했다(`round26`).

**생성한 답의 점수** (심사: Claude(격리 호출))

| 회차 | 방식 | Correctness | Answer coverage | Faithfulness | Context relevance |
|---|---|---|---|---|---|
| `round25`(v6.1) | `two_stage` | 4.925 | 4.700 | 4.950 | 4.675 |
| `round26`(v6.2) | `two_stage` | 4.975 | 4.725 | 4.950 | 5.000 |
| `round25`(v6.1) | `multi_agent` | 4.950 | 4.825 | 4.950 | 4.775 |
| `round26`(v6.2) | `multi_agent` | 4.975 | 4.775 | 4.950 | 5.000 |

- Context relevance는 모두 만점이 돼 이번 답에서는 chunk Recall@5와 겹친다.
