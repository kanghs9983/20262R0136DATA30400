# 연구자료 요약

- **최고 기록과 파일** — v649_leaf384_mean, 로컬 Main **0.86800**, Alt **0.86050**, 사용자 보고 Kaggle Public **0.85970**. 이전 v649 Public **0.85748** 대비 +0.00222 (+0.222 percentage points). 공개 점수 기록은 보존된 CSV SHA와 연결된다. 실제 Private 선택·점수는 미확인.
- **주요 로컬 최고** — 동일한 4,000개 두 경로에서 v788_disputed_seats **0.87500 / 0.86550**. Public **0.85678**. 후보 가용성 편향과 반복 검증 사용이 있어 단순 모델 선택 근거로 제한한다.
- **최신 실험** — C161 mean scale refit은 mean 대비 Main −3건, Alt 0건. 추가 CSV 없음.
- **실제 최종 방법** — Reference-aware hybrid candidate generation, listwise fusion, 10-round cross-query competition 및 참조 위치 보존을 갖춘 v649에 384-token E5-large v1과 gold/expanded head의 평균 logit difference를 붙였다.
- **최종 오답의 주 후보 내부 비율** — Main 449/528 (85.0%), Alt 471/558 (84.4%). 후보보다 최종 후보 내 판별이 큰 병목이다.
- **필수 baseline 통지** — BM25/Dense/Fine-tuned LTR의 로컬은 0.18750/0.02275/0.40150. 각 Kaggle Public 점수는 기록 N/A. 세 생성 CSV는 있다.
- **조사 범위** — 원장 6,125행(3,425 실험 ID, 127 partition), 통합 3,468행, Python AST 1,815개, Git 커밋 1,918개, 파일 13,663개, 숫자 JSON 2,177개, 외부 로컬 cache 2,808개 목록. 버전 1~810 및 이후 주요 연구를 계보로 추적했다. 모든 binary나 모든 코드의 실험 단위 동작을 재실행한 것은 아니다.

정리 저장소에서 공식 CSV 결정 재생을 전 19,858행에 대해 검증했다. 전체 원데이터 학습 재현, beam 밖 ground-truth, 미확인 외부 API ledger에 대한 주장은 하지 않는다. 증거는 17_EVIDENCE_INDEX.md를 참조한다.
