# Top-k Recommendation

데이터사이언스 Team Assignment 보고서에 사용한 추천 모델의 구현 코드입니다.

## 주요 흐름

```text
ItemKNN · EASE · TF-IDF 후보 생성
  → 관계·평점·리뷰 특징: 22 → 42개
  → HGB / LightGBM binary / LambdaRank 비교
  → F0·F1·F2: 이미지 미사용 / 평균 / attention 비교
  → R0·R1·R2·R3: ID / 텍스트 / 이미지 / 결합 BPR 비교
  → R2 검색 정보와 콘텐츠 유사도를 결합한 E단계 비교
  → E3: 기존 후보 + 54특징 LambdaRank → 사용자별 Top20
```

최종 제출 코드는 전체 학습 이력으로 특징을 다시 계산하고, 저장된 E3와 R2 모델을 재사용합니다. R2를 전체 데이터로 다시 학습하는 구현은 아닙니다.

## 보고서와 코드의 대응

| 내용 | 주요 파일 (`recommendation/` 기준) |
| --- | --- |
| 데이터 기본 통계 | [`analysis/profile_dataset.py`](analysis/profile_dataset.py) |
| CF·콘텐츠 후보 | `itemknn.py`, `ease_cpu_bounded.py`, `ease_gpu.py`, `metadata_hybrid.py`, `candidate_ranking.py` |
| 상품 집합 관계·22특징 | `itemset_features.py`, `run_itemset_reranker.py` |
| 평점·리뷰 확장 | `rating_features.py`, `review_features.py`, `run_rating_reranker.py`, `run_review_relation.py` |
| binary·LambdaRank 비교 | `run_lgbm_ranker.py`, `lgbm_ranker_training.py` |
| MiniLM 텍스트 표현 | `encode_metadata.py` |
| Qwen 시각 표현·F0/F1/F2 | `multimodal_images_extract.py`, `run_multimodal_42.py`, `multimodal_42_*.py` |
| SigLIP 2·BPR R0/R1/R2/R3 | `lecture_r1_features.py`, `lecture_r1_model.py`, `lecture_r1_train.py`, `lecture_r1_retrieval.py`, `run_lecture_r1.py` |
| 후보 정책 3종 × 42/54특징 | `lecture_e_pools.py`, `lecture_e_features.py`, `lecture_e_train.py`, `run_lecture_e.py` |
| 최종 E3 예측·제출 형식 검증 | `export_lecture_e_submission.py`, `test_lecture_e_submission.py` |
| 공식 지표·독립 검산 | `benchmark_protocol.py`, `verify_review_relation.py`, `verify_lgbm_ranker.py` |
| F·R·E 회수 결과 검산, E paired bootstrap | `reports/*/verify_return.py` |

`configs/`에는 실제 실험 설정과 입력·소스 해시 검증 목록을 보관합니다. `multimodal_n0_*`, `multimodal_images_*`, `vlm_attributes_io.py` 등의 공통 파일은 위 파이프라인의 import 및 소스 검증에 필요한 의존성으로 포함했습니다. 기존 파일명과 디렉터리 구조를 유지했습니다.

## 실행 전제

전체 실험은 Ubuntu 실습 환경의 `.venv-gpu`에서 수행하는 구성입니다. 패키지 의존성은 `requirements.txt`에 정리했으며, PyTorch와 torchvision은 사용하는 CUDA 환경에 맞는 조합이 필요합니다. Qwen 추출기는 코드에서 `transformers==4.57.6`을 확인합니다.

이 저장소는 코드와 설정만 포함합니다. 원본 데이터, 이미지, 임베딩, 분할 파일, 학습 모델, 실험 캐시, 예측 CSV, 회수 결과 압축 파일은 포함하지 않습니다. 실행하려면 각 설정 파일에 지정된 입력과 선행 실험 산출물을 별도로 준비해야 합니다. 입력·소스 해시 검사를 그대로 유지하므로, 저장소를 내려받는 것만으로 전체 실험이 바로 실행되지는 않습니다. `reports/*/verify_return.py`도 해당 회수 결과가 있어야 실행할 수 있습니다.

데이터 없이 제출 형식과 점수 계산을 확인하는 소규모 테스트는 저장소 루트에서 실행합니다.

```bash
python -m unittest discover -s recommendation -p test_lecture_e_submission.py -v
```

이 테스트는 전체 데이터 성능 재현이나 새 학습을 수행하지 않습니다. 일부 다른 테스트·준비 코드는 별도로 보관한 입력 및 fixture를 사용합니다.
