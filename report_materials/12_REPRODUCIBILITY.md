# 재현성 및 실행 환경

## 보관된 최고 제출 재현

- 공식 mean 제출 `submission/v649_leaf384_mean/2024320335_final.csv`. SHA-256 `b14ba994505f12e7b8a55530f53a43a5f668803057ea9f3fce0d4c7e0cb055f1`.
- 보존된 v649 원본 `releases/v649_protected_origin/submission_check.json`의 경로 및 별도 SHA. 기존 원본과 제출을 덮어쓰지 않는다.
- **결정 재생** — 정리한 저장소의 `predict_mean.py`는 제공 catalog/test JSON과 보관된 score/menu asset을 받는다. 입력 SHA 및 출력 SHA를 모두 검증한다. 로컬 asset은 `DATA304/cache/report_final_replay/official_mean.npz` SHA-256 `563bfc572ed4f486df67a3ca8b1531aeef2da52041927cc11ccf105093b29251`. 그 asset은 실제 두 E5 head 추론에서 얻은 점수로 만들었고 original 19,858×10 cache와 전 행 일치한다. 단순 CSV를 다시 저장하는 경로가 아니다.
- **원래 점수 생성** — 원본 폴더의 `leaf384_submission.py`가 오래된 official v649 arrays, E5 v1 벡터·adapter·buyer heads와 pinned tokenizer를 읽는다. 해당 원본을 보존한 환경에서 `python report_materials/analysis_scripts/export_local_replay.py --out cache/report_final_replay/official_mean.npz`. 이미 존재하면 다른 경로 사용. 여기에는 local RTX 3050과 독립 후기 token repair가 필요할 수 있다.
- **원데이터에서 전체 재학습** — historical v649 derived priors, frozen embeddings, repository 밖의 cache/checkpoint 및 전체 학습 입력 provenance가 필요하다. 깨끗한 clone만으로 원본 v649부터 최고점까지 새로 학습하는 재현은 아직 검증 불가다. 공식 배포 링크도 없다. Test row/product order를 암시하는 replay asset과 기존 캐시는 기록대로 로컬만 보존한다. 별도 자산 제공이 필요한 평가자에게 코드와 계보를 구분해서 안내해야 한다.

```bash
bash run.sh final --data /path/to/supplied/data --archive /path/to/local/official_mean.npz
python check_submission.py outputs/final/2024320335_final.csv --data /path/to/supplied/data
bash run.sh baselines --data /path/to/supplied/data
```

Windows PowerShell에서는 `python predict_mean.py --data ... --archive ...`. 저장소 경로에서 `python -B -m unittest test_predict_mean test_pipeline -q`. 단위 테스트는 모델을 재학습하지 않는다.

| 항목 | 기록 |
|---|---|
| Baseline environment | Windows, Python 3.13.11, NumPy 2.4.2, PyTorch 2.9.1+cpu. Pinned requirements.txt. |
| 원본 최종 점수 추론 | 로컬 NVIDIA GeForce RTX 3050 4GB Laptop. 16개 repair windows. GPU 384 seller adapter training은 `DEADLINE_RESEARCH.md` 기준 123.6초, peak allocated 약 1,991 MiB. |
| C143 | seller training 약 402.6초, peak allocated 1,598 MiB, 해당 GPU proof scope. |
| Colab | 과거 L4 시도 및 connector/session 종료 기록이 있지만 최신 mean의 필수 재현 단계가 아니다. |
| 난수 | Baseline seed 42, PyTorch 데이터 순서용 별도 epoch seed, NumPy/Python/torch seeds와 deterministic algorithms. 후속 GPU checkpoint마다 전체 seed와 난수 상태의 완전한 추적은 미확인. Bootstrap seed 304. |
| API | 이 재현은 API 및 업로드 없이 로컬에서 실행. 외부 checkpoint 사전학습은 Compliance 표 참조. |
| 최종 CSV | 19,858 row, ten distinct IDs per row, official query order, exact digest. |

원본 제출과 외부 모델 파일은 종전 경로에 보존한다. 자산 절대 경로 또는 Python 플랫폼이 다르면 원래 학습 경로에는 추가 설정이 필요하다. 최종 결정에 필요한 NumPy만의 replay와 실제 모델 재학습을 논문에서 동일한 주장으로 쓰지 않는다.
