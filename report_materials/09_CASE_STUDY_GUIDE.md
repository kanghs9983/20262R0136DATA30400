# 실제 로컬 사례와 사용 양식

tables/case_coverage.csv에 최대 세 개씩 14종, 각 Main/Alt의 실제 익명 케이스와 정답 순위를 기록했다. 안정적 성공, 어려운 성공, BM25 실패 후 최종 성공, Dense 적중·BM25 실패, 참조 가능 성공, competition 복구, refinement 복구, 신규 mean 성공, 무참조 실패, 후보 생성 실패, 재정렬 실패, refinement 손실, mean in/out 및 유사 후보용 검토 목록이 있다.

로컬 선택 예시는 `main-competition_recovery-1`(성공), `main-refinement_lost_hit-1`(실패), `main-hard_success-1`(대안)이다. 이름과 실제 순위는 CSV를 본다. 비교 Dense 성공/Reference available만으로 채널이 **그 사례를 인과적으로 복구했다**고 쓰지 않는다.

```powershell
python report_materials/analysis_scripts/stage_audit.py --local-cases cache/report_local_cases.csv
python report_materials/analysis_scripts/view_cases_local.py --list
python report_materials/analysis_scripts/view_cases_local.py main-competition_recovery-1
```

원래 캐시의 실제 query_id, 정답 상품 ID, 최종 10개 ID, 각 단계 점수와 rank는 로컬 별도 키 파일이다. Final miss rank 11, 주 후보 밖 rank 301은 sentinel이다. 사용자 본인이 로컬 터미널에서 `--show-reviews` 옵션으로만 상품·후기의 단서를 확인한다. 보기 내용을 외부 도구에 전달하지 않는다.

작성 양식 — case key / 각 단계 rank / 구매 대상을 드러내는 요소 / 실제 상위 오답과의 차이 / 왜 기존 점수로 반영되지 않았는지 / 불확실성. English phrase: *The target entered (or left) the top ten after [stage]; the locally verified evidence suggests [interpretation].* 관측과 사후 해석을 구분한다.

## Two anonymized examples from local Main

Both targets entered the 300-candidate pool. Each row tracks the same item across the four stages in [case coverage](tables/case_coverage.csv).

| Example | Reference | Before competition | After competition | Protected v649 | Leaf384 mean |
|---|---|---:|---:|---:|---:|
| Recovery | No | 11 | 9 | 9 | 9 |
| Lost hit | Yes | 7 | 8 | Outside top ten | Outside top ten |

In the first case, competition moved the target across the cutoff. In the second, the target remained inside after competition and left during later slate selection. Its absence predates the mean correction. The recorded value 11 in a truncated final list denotes a miss, not a measured exact rank. These illustrative traces do not identify causal effects. The public record excludes review text, paraphrases, query keys and product IDs.
