# 성능 비교 실험

> **기록 문서다.** 여기의 점수와 측정값은 적힌 실행과 버전 시점의 값이고 현재 값이 아니다.</br>
    현재 점수와 비용은 [07 결과](docs/07_결과.md)의 "현재 결과" 한 곳에만 있다.

팀 프로젝트 최종 RAG와 이 저장소의 두 가지 답변 방식을 **같은 문서·같은 평가셋·같은 local LLM**으로 측정해
비교한다. 설정은 [`experiments/config.yaml`](experiments/config.yaml), 실행기는
[`scripts/run_experiment.py`](scripts/run_experiment.py)이다.

| 시스템 | 설명 |
|---|---|
| **팀 최종 RAG** (`team_final`) | [`adover134/RAG_project`](https://github.com/adover134/RAG_project) `main` — 코드 무수정 |
| **현 버전 기본** (`current_default`) | 이 저장소, `HWP_RAG_ANSWER_STRATEGY=two_stage` |
| **현 버전 multi-agent** (`current_multi_agent`) | 이 저장소, `HWP_RAG_ANSWER_STRATEGY=multi_agent` (DB는 기본과 공유) |
| (보조) **팀 최종, CSV 단축 끔** (`team_final_no_csv`) | 위 팀 시스템과 같은 DB·코드에 `CSV_SHORTCIRCUIT_ENABLED=false`만 다름. 요청한 3개 시스템 밖의 보조 측정 — 아래 "엑셀 입력의 영향" 참고 |

## 비교 조건 (공정성)

- **문서만 동일, DB는 각자 방식**: 같은 57개 문서(hwp 24 · hwpx 18 · pdf 15)를 팀 버전은 팀 pipeline으로,
  현 버전은 새 parser(HWP/HWPX)·팀 원본 PDF 경로로 각각 색인한다. 현 버전 두 방식은 DB를 공유한다.
- **같은 엑셀 입력**: `입찰공고목록_20260808_20260809.xlsx` 한 파일을 모두에 넣는다(공고명이 문서 파일명과 57/57 일치).
  팀 버전은 자기 schema(`data_list.csv`)로 변환해 읽고(엑셀에 없는 금액·요약·본문 column은 빈 값), 현 버전은
  문서 존재 판정에 같은 엑셀을 읽는다(`src/utils/bid_list_xlsx.py`).
- **LLM 역할**: 답변 생성·질의의도, parser skill의 header 판단(계층 추출)은 local `gpt-oss:20b`이고, **채점(Judge)은 항상 Claude(subagent)**다(아래 "채점 방식"). 팀 코드는
  `OPENAI_BASE_URL` 환경변수로 같은 local endpoint를 쓴다(코드 수정 없음). skill은 Ollama 전용 backend가
  아니라 문서화된 OpenAI 호환 backend(`--backend openai --base-url http://localhost:11434/v1`)로 호출한다.
- **loader 버전**: 현 버전의 HWP/HWPX loader는 parser skill(`korean_official_document_parser_skill`)이고 그 안에서 kordoc을 쓴다.
  재현하려면 skill commit과 kordoc 버전을 맞춰야 한다. `main1`은 kordoc 4.9.0으로 만들었다. 이후 skill을 kordoc **4.24.29**로 올렸다
  (skill commit `07880b9`). 테두리 없는 틀 표를 4.17.0부터 글로 풀어내서, 4.9.0에서 `합계: :, 85,530,000: 100, %`처럼
  깨지던 줄이 정상이 된다. 42개 HWP/HWPX 문서에서 낱말 63,107개 중 74개가 달라졌지만 전부 서식 차이(구버전의 `1.:`·`28:` 같은 오변환,
  또는 `<sup>`/`<sub>` tag로 감싸짐)였고 내용 누락은 없었다. 이 변경 뒤의 값은 `main1`과 직접 비교하지 않는다.
- **같은 평가셋·같은 top_k(5)**: 저장소의 기존 평가셋을 수정 없이 사용한다(아래). 팀 기본 top_k는 10이지만 평가에서는 5로 통일했다.
- **채점은 한 곳에서**: 질의 실행만 시스템별 process에서 하고, 모든 지표는 이 저장소의 코드로 계산하고, Judge 점수는 Claude subagent가 채점한 결과를 가져와 쓴다(`scripts/claude_judge.py`).
- **팀 pipeline의 hwpx**: 팀 전처리기는 `.hwp`만 PDF로 바꾸고 `.hwpx`는 처리하지 않는다. 코드를 고치지 않고,
  팀이 쓰는 것과 같은 LibreOffice(`soffice`)로 hwpx 18건을 먼저 PDF로 바꿔 입력 폴더에 넣는다.

## 평가셋

| 이름 | 파일 | 문항 | 용도 |
|---|---|---|---|
| `new20` | `eval_resources/eval_dataset_new20.yaml` (m1\~m20) | 20 | 기존 문항 |
| `new20_v2` | `eval_resources/eval_dataset_new20_v2.yaml` (n1\~n20) | 20 | 팀 프로젝트 당시 쓰지 않은 신규 문항(일반화) |

`new8`, `57docs`는 config에서 `enabled: true`로 켤 수 있다(기본 꺼짐). 평가셋 파일은 수정하지 않는다 —
정답 핵심값은 `expected_answer`에서 자동 추출하고, 회귀·수치 비교 tag는 config에 둔다.

## 지표

| 그룹 | 지표 | 측정 방법 |
|---|---|---|
| 검색 | Context Hit Rate@3/@5 | 정답 핵심값(금액·일수·날짜 등)이 상위 K 검색 텍스트에 **모두** 있는 문항의 비율. 핵심값이 추출되는 문항만 대상(N 병기) |
| 검색 | 핵심값 MRR / 문서 단위 MRR | 핵심값이 처음 모두 확보된 순위의 역수 평균 / 정답 문서가 처음 나온 순위의 역수 평균 |
| 검색 | Header Context Inclusion | 상위 K chunk 중 대분류·중분류(`section_level1/2`) metadata가 보존된 비율 |
| parsing·chunking | 색인된 문서 수, chunk 수·길이, 섹션 metadata 보유 chunk 비율 | DB 전체 chunk dump 기준 |
| parsing | 표 데이터 정합률 (종단) | [`experiments/table_samples.yaml`](experiments/table_samples.yaml)의 정답 `라벨: 값` 쌍이 해당 문서 chunk에 그대로 존재하는 비율. 단계별 값은 아래 "표 지표" 절 |
| parsing | 구조 회귀 통과율 | 과거에 틀렸다가 고친 문항(config `tags.regression`)의 Correctness ≥ 4 비율 |
| 답변 | Correctness (1\~5) | LLM Judge. 전체 / 기존 문항 / 신규 문항(일반화) 분리 |
| 답변 | 수치 비교 정확도 | 수치 비교 문항(config `tags.numeric_compare`)에서 기대 값·승자를 문자열로 판정(LLM 미사용) |
| 비용 | API 비용 | 모든 호출이 local endpoint인지 확인한 결과(원격이면 `-`) |
| 비용·지연 | 단계별 소요 시간 | 색인(문서당·전체), 질의 분석·검색·근거 추출·답변 생성·전체(질의당 초) |

chunk ID는 DB마다 달라서 chunk 단위 Recall은 시스템 간 비교에서 제외했다.

## 채점 방식 (Judge)

**생성은 local gpt-oss:20b, 채점은 항상 Claude다.** gpt-oss는 성능이 낮고 자기 답변을 스스로 채점하게 되기 때문이다.
별도 API 키 없이 subagent(Opus)가 채점한다. `scripts/claude_judge.py export`가 저장된 답변(`<run>/<system>_raw.json`)을
시스템·실행 식별 없이 섞은 batch로 내보내고(10건씩), subagent가 `src/evaluation/llm_judge.py`의 rubric(Correctness, Answer coverage,
Faithfulness, Context relevance 각 0\~5점과 한 문장 근거)으로 항목을 독립적으로 채점한 뒤, `import`가 결과를 검증(빠진 항목, 0\~5 정수)해
`run_experiment.py evaluate`가 읽는 cache로 옮긴다. 입력은 질문, 기대 답변, context(근거 + 검색 상위 5개 chunk), 생성 답변이다.
`evaluate`는 Claude 채점 cache가 없으면 gpt-oss로 대신 채점하지 않고 멈춘다. 결과 파일은 `eval_resources/claude_judge/round*/`에 있다.

**이전 gpt-oss 채점과의 비교.** 같은 답변 120건(`dbcmp3` 팀 DB·최신 DB, `dbcmp4`)을 두 심사관이 채점했다(gpt-oss 채점은 `judge_cache_gptoss_ref/`에 보존).

| 항목 | gpt-oss 채점 | Claude 채점 |
|---|---|---|
| Correctness (팀 DB / 최신 DB `dbcmp3` / `dbcmp4`) | 4.475 / 4.425 / 4.550 | 4.525 / 4.550 / 4.675 |
| Context relevance (같은 세 칸) | 4.750 / 4.775 / 4.875 | 4.300 / 4.325 / 4.450 |
| Correctness가 다른 문항 (120건 중) | gpt-oss가 더 낮게 19, 더 높게 7 | (같음 94) |

gpt-oss는 정답 값을 모두 담은 답변을 4점으로 깎는 경우가 많았고(Claude 5점), Context relevance는 0.45점쯤 후하게 줬다.
그래서 이전의 gpt-oss 채점값은 참고용으로만 두고, 보고하는 점수와 개선 판단은 Claude 채점을 기준으로 한다.

**Answer coverage 기준이 라운드마다 달랐다(2026-11-02 확인).** rubric의 Answer coverage는 "기대 답변의 핵심 정보가 빠짐없이 들어 있는가"인데, 기대 답변에 붙은 괄호 안 세부 내역(추정가격, 부가세, 동복/하복 금액 등)을 감점 대상으로 볼지가 rubric에 적혀 있지 않았다. Correctness에는 "주된 값(괄호 밖) 기준"을 지시문에 넣었지만 Answer coverage에는 넣지 않았다.
그 결과 `round3`(`dbcmp6`)에서는 괄호 안 세부 내역이 빠진 답변도 5점(예: 이유 "주된 값을 빠짐없이 포함한다")이었고, `round7`(`dbcmp8`)에서는 같은 답변이 4점(예: "주된 값은 포함했으나 괄호 안 추정가격과 부가가치세 내역은 빠졌다")이었다. 답변 문자열이 같은 26문항 중 Answer coverage가 달라진 것이 10문항(9개 하락)이었다(Correctness와 Faithfulness는 0문항).
다른 라운드(`round4`\~`round6`)가 어느 쪽 기준이었는지는 확인하지 않았다. 따라서 라운드가 다른 Answer coverage 점수는 직접 비교하지 않고, 기준을 rubric에 명시하는 일은 1.2 ③(채점기 개선)에서 한다. 기준을 명시하면 이전 점수와 비교가 안 되므로 그때 다시 채점한다.

## 직접 실행하기

사전 준비 (한 번만):

```bash
# 1) 저장소 3개를 같은 폴더(예: ~/project/) 아래에 둔다
cd ~/project
git clone https://github.com/adover134/RAG_project.git                          # 팀 프로젝트 최종 RAG
git clone https://github.com/adover134/korean_official_document_parser_skill.git  # 문서 로딩(HWP/HWPX → Markdown) skill
#   (skill을 다른 위치에 두면 HWP_SKILL_DIR 환경변수로 알려준다)

# 2) Python 환경(langc) — LibreOffice(soffice)와 node(npx → kordoc, 최초 실행 때 자동 다운로드)도 필요하다
conda activate langc
pip install -r requirements.txt

# 3) Ollama 서버를 **컨텍스트 길이를 키워서** 띄우고 모델을 받는다(다른 터미널)
OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1 ollama serve
ollama pull gpt-oss:20b
```

> **3)의 `OLLAMA_CONTEXT_LENGTH`를 빼면 안 된다.** Ollama의 OpenAI 호환 endpoint(`/v1`)는 요청마다 context
> 크기를 지정할 수 없어 기본 4096token으로 동작한다. gpt-oss:20b는 추론 token까지 그 안에서 쓰므로, prompt가
> 조금만 길어도 응답이 중간에 잘려 본문이 비고(`finish_reason: length`), parser가 `JSONDecodeError: Expecting
> value`로 실패한다. 질의 단계의 답변·Judge 호출도 같은 `/v1`을 쓰므로 같은 설정이 필요하다.

문서는 `RAG_프로세스_테스트_데이터_원본/`(저장소 root, git 추적 안 함)에 있어야 한다.

전체 실행(입력 준비 → DB 구축 → 질의 → 채점 → 표):

```bash
python scripts/run_experiment.py all --run-id main1
```

단계별 실행(중간에 멈춰도 같은 `--run-id`로 이어서 실행한다):

```bash
python scripts/run_experiment.py prepare  --run-id main1   # hwpx→PDF 사전 변환, 엑셀 배치
python scripts/run_experiment.py build    --run-id main1   # 시스템별 DB 구축(오래 걸림)
python scripts/run_experiment.py dump     --run-id main1   # DB 청크 덤프
python scripts/run_experiment.py query    --run-id main1   # 질의 실행(원시 결과)
python scripts/run_experiment.py evaluate --run-id main1   # Judge·지표 채점
python scripts/run_experiment.py report   --run-id main1 --write   # 표 출력 + 아래 결과 절 갱신
```

자주 쓰는 옵션:

```bash
--systems team_final current_default      # 일부 시스템만
--limit 3                                  # 데이터셋별 앞 3문항만(드라이런)
--repeat 3                                 # 같은 문항 3회 반복(비결정성 편차 확인)
--config experiments/config.yaml           # 다른 설정 파일
```

결과 파일은 `eval_resources/experiment_runs/<run-id>/`(git 추적 안 함)에 쌓인다: `<system>_raw.json`(원시 응답),
`<system>_chunks.json`(DB dump), `<system>_build.json`(색인 시간), `summary.json`(지표·문항별 점수).

## DB 비교: 같은 process에 팀 DB와 최신 DB (사전 측정, 2026-11-01)

### 현재 코드 전체 실행 (`eval_20261127`, 2026-11-27, 채점: Claude subagent)

목록 답 후처리와 줄 제한 수정(`b4784d3`, `204e084`) 뒤의 코드(commit `3d9c004`)로 `two_stage`와 `multi_agent`를 40문항씩 새로 실행하고 80개 답을 모두 채점했다(rubric v2, `eval_resources/claude_judge/round16/`).
2026-11-28에 채점 입력과 비교 질문 규칙을 고치고(rubric v3) 같은 답을 다시 채점했다(`eval_resources/claude_judge/round17/`, [채점기 개선](docs/judge_improvement.md)).
같은 날 규칙 문장을 한 번 더 고쳐(rubric v4) 다시 채점했다(`eval_resources/claude_judge/round18/`).
v2 \~ v4에는 승인하지 않은 기준이 있어, 팀 rubric과 승인받은 추가 기준 3개(v5)로 다시 채점했다(`eval_resources/claude_judge/round19/`). 현재 값은 이 채점이다.
점수, 시간, token, 환산 요금은 [07 결과](docs/07_결과.md)에만 적는다.

## 실험 결과

> **당시의 후속 계획(이후 `dbcmp7`에서 실시):** 엑셀에 사업 금액·요약이 없어 팀 CSV 단축 경로가 금액류 질문에 오답을 낸다. 이를 해소하려면 팀 프로젝트처럼 입찰공고목록에 해당 정보를 보강해야 한다. 나라장터가 11월 2일 재개되면 해당 날짜(2026-08-08 \~ 08-09) 공고의 금액·요약을 엑셀에 추가한다. 엑셀은 질의 시점에만 읽히고 DB 구축에는 쓰이지 않으므로 **팀 DB는 그대로 재사용**하고, 현 버전 DB는 새 kordoc(4.24.29)과 최종 평탄화 코드로 `main2`로 이미 다시 만들었다(57/57). 이후 질의·채점을 새 `run-id`로 다시 돌린다. 이 `main1`의 질의·채점은 금액 column이 없는 입력 기준이라 새 결과와 합치지 않고 참고로만 둔다.

<!-- RESULTS:BEGIN -->
(`report --write`가 채우는 자리이고 쓰지 않았다. 실행별 결과는 위의 각 절에, 현재 결과는 [07 결과](docs/07_결과.md)에 있다)
<!-- RESULTS:END -->

## 한계와 주의

- **Judge는 Claude(Opus subagent)이고 1회 채점이다.** 같은 답변도 채점이 한 단계씩 흔들릴 수 있고, 정답 값은 맞고 부가 값만 빠진 답변을 4점으로 줄지 5점으로 줄지는 심사관 판단이다.
  40문항에서 0.1점대 평균 차이는 통계적으로 구분되지 않는다. 심사 모델이 답변 생성 모델과 다르므로 자기 평가 편향은 없다.
- `temperature=0.0`이어도 local 모델은 실행마다 결과가 달라질 수 있다(이 프로젝트에서 실측됨). 한 번 실행한 결과는
  편차 범위 안에서 해석해야 하며, `--repeat`로 반복해 평균과 편차를 확인할 수 있다.
- 팀 버전은 엑셀에 금액·요약·본문이 없어서 CSV 기반 단축 경로(금액류 질의의 즉답)가 쓰일 수 없다. 팀 버전이
  원래 받던 `data_list.csv`와 입력이 다른 조건이다.
- 핵심값은 `expected_answer`의 숫자·날짜만 대상으로 하므로, 숫자가 없는 정답(예: 낙찰 방식)은 Context Hit 지표에서 제외된다.
- 이 노트북(GPU 8GB)에서는 gpt-oss:20b가 VRAM을 넘어 느리다. 전체 실행은 수 시간 걸릴 수 있다.
