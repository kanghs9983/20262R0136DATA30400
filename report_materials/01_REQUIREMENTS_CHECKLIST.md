# 교수님 요구사항 점검

final_project.pdf 7쪽을 직접 확인했다. 영문 ACM Small 공식 템플릿 PDF 최대 8페이지, Kaggle Private 50%, 보고서 50%, GitHub 커밋 10개 이상 +2%다.

| 요구 | 상태 | 근거 |
|---|---|---|
| 전체 방법·설계 근거·훈련·예측 Figure | 자료집 준비 | Figure 1, 본문 03·04·11 |
| BM25, Dense Retrieval, Fine-tuning with Learning-to-Rank | 구현·로컬·예측 확인 | 06 및 Table 1 |
| 세 baseline의 Kaggle Recall@10 | **세 개 Public 증빙 N/A** | 교재 p.6, README, predict metrics |
| 성공 1·실패 1, 리뷰 단서 | 로컬 검증 사례 확보 | 09, case_coverage.csv, private case keys |
| 구체적인 재현 README 및 다단계 .sh | 정리 저장소에 반영 | run.sh, README, 12 |
| 외부 평가자의 최고점 완전 재현 | 점수 파일 Git 포함 및 CSV 재생 검증, 원데이터 재훈련 미확인 | 12 |
| 레포 지정 이름·공식 CSV 이름 | 확인 | 20262R0136DATA30400, 2024320335_final.csv |
| Kaggle 팀 지정 User ID·Private 선택, LMS 제출 | 미확인 | 인증 대상 |
| ACM English 8-page final paper | 본 작업은 자료집 | 사용자 작성 대상 |

안내문 p.7에서 여러 단계라면 전체 실행 .sh 및 대용량 중간 파일/모델 경로를 요구한다. 표에는 Local 옆에 Public을 두고, 미확인 Public 및 Private을 로컬로 대체하지 않는다. [ACM Small Standard Format](https://www.overleaf.com/latex/templates/association-for-computing-machinery-acm-small-standard-format-template/sksvmbxyfhnw).
