# 성능 비교 실험

> 현재 점수와 비용은 [07 결과](docs/07_결과.md)의 "현재 결과" 한 곳에만 있다.

팀 프로젝트 최종 RAG와 이 저장소의 두 가지 답변 방식을 **같은 문서·같은 평가셋·같은 local LLM**으로 측정해
비교한다. 설정은 [`experiments/config.yaml`](experiments/config.yaml), 실행기는
[`scripts/run_experiment.py`](scripts/run_experiment.py)이다.

| 시스템 | 설명 |
|---|---|
| **팀 최종 RAG** (`team_final`) | [`adover134/RAG_project`](https://github.com/adover134/RAG_project) `main` — 코드 무수정 |
| **현 버전 기본** (`current_default`) | 이 저장소, `HWP_RAG_ANSWER_STRATEGY=two_stage` |
| **현 버전 multi-agent** (`current_multi_agent`) | 이 저장소, `HWP_RAG_ANSWER_STRATEGY=multi_agent` (DB는 기본과 공유) |
| (보조) **팀 최종, CSV 단축 끔** (`team_final_no_csv`) | 위 팀 시스템과 같은 DB·코드에 `CSV_SHORTCIRCUIT_ENABLED=false`만 다름. 요청한 3개 시스템 밖의 보조 측정 — 아래 "엑셀 입력의 영향" 참고 |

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

## 팀 process 재실행 방법 (2026-11-30, `teamcmp_20261130`)

점수와 시간은 [07 결과](docs/07_결과.md)의 "팀 process와의 비교" 절에만 있다. 여기에는 다시 실행하는 방법만 적는다.

1. 팀 project를 `.git`, `.idea`, `.omc`, `.env` 없이 `experiments/work/teamcmp/team_proj/`(git 제외)에 복사하고, 복사본의 `data_index/chroma_B`를 현재 DB(`data_index/chroma_B`)의 복사본으로 바꾼다.
2. 빈 `.env`를 `teamcmp/`와 `teamcmp/team_proj/`에 만든다. 만들지 않으면 팀 code가 위 폴더로 올라가며 이 저장소의 `.env`를 읽는다.
3. `experiments/config.yaml`을 복사한 `teamcmp/config.yaml`에 system `team_on_cur_db`(`kind: team`, `project_root`는 복사본, env `CSV_SHORTCIRCUIT_ENABLED=true`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)를 더하고 `llm.model`을 `gpt-oss:20b-batch256`으로 둔다.
4. 실행 전에 팀과 같은 cache 설정으로 embedding(`jhgan/ko-sroberta-multitask`)이 768차원을 내는지 확인한다. 팀 code는 load 실패를 출력 없이 넘긴다.
5. Ollama를 `OLLAMA_CONTEXT_LENGTH=32768`, `OLLAMA_NUM_PARALLEL=1`로 새로 띄우고 warm start한 뒤 `run_experiment.py --config … query --run-id <id> --systems team_on_cur_db`를 실행한다. log에 `기존 Chroma 컬렉션 재사용: count=1207`이 있어야 한다.
6. 채점 입력은 `chroma_B` 복사본과, `파일명`을 팀의 원본 파일명으로 바꾼 `metadata.csv` 복사본을 담은 폴더를 `claude_judge.py export --data-index`에 준다. 팀 단축 답의 머리글을 현재 방식과 같게 하려는 것이며 채점 code는 바꾸지 않는다. 이후 순서는 [채점 규칙](docs/judge_rules.md)의 사용법과 같고, `eval_history.py`는 실행하지 않는다.

