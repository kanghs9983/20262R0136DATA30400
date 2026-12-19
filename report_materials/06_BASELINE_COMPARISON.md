# 공식 비교 실험 세 가지

| Method | Local R@10 | Kaggle Public R@10 | Hits | Code |
|---|---:|---:|---:|---|
| BM25 lexical retrieval | 0.18750 | N/A | 750/4,000 | main.bm25_index, main.retrieve |
| Catalog-only contrastive dense bi-encoder | 0.02275 | N/A | 91/4,000 | main.fit_encoder, neural.BiEncoder |
| Supervised listwise fine-tuned dense bi-encoder | 0.40150 | N/A | 1,606/4,000 | main.fit_encoder, neural training and fine-tuning |

세 결과는 seed 42 / 제품 그룹 16,000 fit + 4,000 held / 50,000 검색이다. BM25 k1=1.2, b=.75, vocab 최대 40,000. Dense는 catalog TF-IDF 96d SVD로 EmbeddingBag을 초기화하고 단어 dropout 두 view로 대조 학습. LTR는 같은 embedding weight 전체를 label, in-batch positives, 각 query BM25 비정답 한 개의 listwise CE로 fine-tuning한다. 외부 pretrained Transformer 미세조정이라고 쓰지 않는다. 고정 Dense embedding 위에 다른 랭커만 학습한 실험과 구별한다.

근거는 outputs/validate_{bm25,dense,ltr}_metrics.json 및 validation CSV. 공식 테스트 예측은 outputs/<method>/predictions_<method>.csv. predict metrics의 Kaggle 항목 null과 당시 README의 미제출 기록 확인. 최저 비용 보완은 이 세 CSV를 2024320335_final.csv로 각 폴더에서 복사해 필요 시 참가자가 직접 제출하는 것이다. 원본 정상이라면 새 모델 학습이나 GPU가 필요 없다. 저장된 test 추론시간은 약 296/68/222초, 일부 cache 사용. 실제 독립 score receipt가 오면 N/A를 해당 Public R@10으로 교체한다.
