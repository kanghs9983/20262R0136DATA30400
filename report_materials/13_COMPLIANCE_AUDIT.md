# Honor Code 및 모델 계보

| 점검 | 판정 | 실제 증거와 영향 |
|---|---|---|
| 제공 raw files, 정답 행 사용 | PASS (확인한 방법) | Baseline·C148/C149는 catalog/train_gold/test_queries 제공 데이터. Hidden label을 읽는 경로는 확인한 주요 코드에서 발견되지 않았다. 전체 역사까지 보증할 수는 없다. |
| Test unlabeled self-training | PASS (안내문 p.5의 제공 데이터 허용 범위) | C149는 제공 test 리뷰를 통해 만든 pseudo-label 4,110개만 사용. 실제 정답 아님. 보고서에 필수로 명시. 이전 exact duplicate filter와 gold item exclusion 확인. |
| E5 v1 | PASS (신규 구성의 식별 및 사용자 전달 Q&A 범위) / provenance 보강 필요 | `intfloat/e5-large` original v1 revision `4dc6d853a804b9c8886ede6dda8a073b7dc08a81`. E5 논문과 공식 레시피에 CCPairs 및 supervised mixture 문서가 있다. 거대 사전학습 corpus 전체 레코드의 독립 감사까지 완료된 것은 아니다. [E5 model card](https://huggingface.co/intfloat/e5-large), [Microsoft E5 recipe](https://github.com/microsoft/unilm/blob/master/e5/README.md). |
| E5 v2 | VIOLATION if used under the reported course clarification / final usage UNVERIFIED in all parents | 사용자 제공 교수 Q&A에서 `intfloat/e5-base-v2` 금지. 신규 mean delta 소스에서는 사용 확인되지 않음. 과거 이름·캐시가 있다고 해당 모델의 실제 사용을 단정하지 않음. |
| MiniLM cross-encoder lineage | RISK | `cross-encoder/ms-marco-MiniLM-L6-v2` 계열의 official MS MARCO 문서 존재. `v102`의 pinned base and weight checks와 v119/v121 연결 정황은 있지만 origin checkpoint가 train-input hash를 저장하지 않았다. mean은 v649의 frozen 이전 점수와 선택을 이어받는다. [Official model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). |
| MPNet | PASS (확인한 v649 선택 checkpoint 범위) / excluded model separate | `microsoft/mpnet-base` rev `6996ce1e91bd2a9c7d7f61daec37463394f73f09`, original MLM corpus 설명. `sentence-transformers/all-mpnet-base-v2`는 sampling config에 Amazon QA가 있어 제외. `mpnet_screening.md` 참조. [MPNet paper](https://arxiv.org/abs/2004.09297). |
| Qwen 기반 실험 | RISK (과거) | 별도 historical branch/LoRA 및 archived CSV 흔적을 확인. 현 신규 mean의 직접 구성과 정리 저장소에서 배제. 각 과거 실행의 외부 조건이나 확정 사용 범위는 개별 원장 확인이 필요. |
| Cross-query cohort | RISK | frozen v649에 여러 제공 query의 경쟁 점수 사용. mean export는 이를 새로 계산하지 않았지만 영향이 상속된다. 제공 test 데이터 사용 허용 문구만으로 cohort 처리의 구체적인 교수 판단을 추정하지 않는다. |
| 외부 서비스 / API | UNVERIFIED (전체 과거) | 코드 지원 API는 안내문상 GPT-4o mini, 최대 1,000회 및 모든 I/O 별도 제출. 이번 분석에서 리뷰 전송/유료 API 호출 없음. 전체 과거 호출·모델·I/O ledger와 리뷰 이전 경로 완전성은 검증 불가. |
| Test-hidden label / 외부 web data | UNVERIFIED (전체 과거) | 핵심 원본 steam에서 근거 없음. 논문·모델 카드 조사와 학습 데이터 사용은 다르다. |
| Git/ZIP 외부 전달 | PASS (이번 자료집 검토 범위) | 제출 저장소에 후보 순번·점수·마스크·슬롯 수·입력 해시를 담은 공식 재생 파일을 포함했다. 리뷰 텍스트, 실제 사례 ID, 제출 CSV와 학습 모델은 로컬에 보관했다. |

`releases/v649_protected_origin/submission_check.json`, `mpnet_screening.md`, `leaf384_data.py`, `leaf384_new.py`, `DEADLINE_RESEARCH.md`의 provenance 문단을 사용했다. 외부 Colab의 실행·아카이브 기록과 외부 LLM API 호출 여부를 동일시하지 않는다. 위험이 해소되어야 한다면 과거 점수의 완전한 계보를 재확인하거나, 별도 적법한 공통 기준 생성이 필요하다. 후자의 성과를 원본 v649 성과로 대체할 수 없다.

The checkpoint-name census recorded nine exact names across 32 static/cache observations. See tables/checkpoint_name_inventory.csv. Research references to E5-small, ColBERT, SPLADE, Google BERT, and Qwen are tracked with explicit source locations. A mention or cache directory does not establish that a model was executed, allowed, used in a submission, or part of the final ancestry. The MPNet exclusion was separately checked against the pinned model card and training configuration.
