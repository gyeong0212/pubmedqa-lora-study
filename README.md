# PubMedQA: Fine-tuning, LoRA Implementation & Hyperparameter Study

Qwen2.5-1.5B-Instruct와 PubMedQA를 사용한 미세조정 비교, PyTorch LoRA 직접 구현, 144개 하이퍼파라미터 탐색을 정리한 프로젝트입니다.

## 구성과 본인 구현 범위

| 주제 | 구현·분석 내용 | 보고서 |
|---|---|---|
| 미세조정 방법 비교 | Baseline·PEFT LoRA·Full FT, restricted CE, 검증 점수 기반 모델 선택, 3-seed soft voting, Maybe 데이터 보강 | [보고서 1](reports/01_finetuning_comparison.pdf) |
| LoRA 직접 구현 | A/B 저랭크 행렬, 원본 가중치 동결, q/v/o 계층 교체, 저장·검증, PEFT 비교 | [보고서 2](reports/02_lora_from_scratch.pdf) |
| 하이퍼파라미터 탐색 | 적용 모듈·rank·alpha/r·학습률 144개 조합과 파라미터 효율 분석 | [보고서 3](reports/03_lora_hyperparameter_study.pdf) |

PEFT는 첫 번째 실험과 sweep의 라이브러리 기준선입니다. 직접 구현한 LoRA는 [v11_direct_lora.py](assignment2/src/v11_direct_lora.py)에 있습니다. 기반 모델과 데이터셋은 외부 자원이며, 이 저장소의 기여는 학습·평가 코드, 직접 구현 계층, 비교·탐색 및 오류 분석입니다.

## 대표 결과

**실험 1·2: fold3 고정 분할, train/dev/test=450/50/500, seed 42/43/44, 확률 평균 앙상블**

| 방법 | Accuracy | Macro F1 |
|---|---:|---:|
| PEFT LoRA | 0.724 | 0.536 |
| Full fine-tuning | 0.722 | 0.593 |
| 직접 구현 LoRA | 0.712 | 0.526 |
| PEFT LoRA + Maybe 50개 | 0.716 | 0.546 |
| Full FT + Maybe 50개 | 0.740 | 0.557 |

데이터 보강은 사례 추가와 클래스 가중치 변경(1/1/1.5 → 1/1/1)을 함께 적용했습니다. 결과 차이를 데이터 추가 하나의 효과로 단정하지 않습니다.

**실험 3: fold0, seed42, 입력 길이 1024, 검증 Accuracy 기준 checkpoint 선택**

144개 조합에서 관측된 최고 test Accuracy는 **0.754**입니다(All-linear, r=32, alpha=128, lr=2e-5). Full FT 학습률 세 개 중 관측된 최고값은 0.744입니다. 이 값들은 여러 test 결과를 비교한 탐색 수치이며, 독립적인 최종 검증 성능으로 해석하지 않습니다. 실험 1·2와 분할·프롬프트·손실·선택 기준이 달라 직접 순위를 매기지 않습니다.

## 코드와 결과 찾기

```text
assignment1/src2/v11/          미세조정 비교의 기준 실험
assignment1/src2/add_v11/      Maybe 50개 보강 (보고서 설정 복원)
assignment1/src2/              이전·후속 실험 코드도 보존
assignment1/output2/           JSON/CSV 설정·결과·학습 기록
assignment2/src/               LoRA 직접 구현·PEFT 비교
assignment2/src2/              144개 sweep·Full FT·zero-shot·그림 생성
assignment2/checkpoints/       직접 구현 실험의 경량 결과만 포함
assignment2/checkpoints2/      sweep 및 추가 기록의 경량 결과만 포함
results/                      실험 인덱스 CSV와 기존 Excel
reports/                      제출 보고서 3개
docs/                         실행 방법·실험 목록·보고서 정정
```

`checkpoints`라는 기존 이름은 코드 경로 호환을 위해 유지했습니다. 모델 가중치·optimizer·토크나이저는 포함하지 않습니다. Assignment1의 기존 10-fold `src/` 코드는 이번 공개 범위에서 제외했습니다.

- [실행 방법](docs/REPRODUCIBILITY.md)
- [이전·후속 실험 목록](docs/EXPERIMENTS.md)
- [전체 실험 test 지표 인덱스](results/assignment1_experiment_summary.csv)
- [144개 sweep 전체 결과](results/lora_sweep_144.csv)
- [보고서 정정 및 한계](docs/REPORT_NOTES.md)
- [데이터 출처와 보강 데이터](docs/DATA.md)

결과표는 `python scripts/build_summaries.py`로 재생성할 수 있습니다. GPU 없이 기존 결과를 읽고 그림을 생성할 수 있으며, 학습·모델 재평가에는 BF16 지원 CUDA GPU와 별도의 모델 다운로드가 필요합니다. 검증 범위는 [검증 기록](docs/VALIDATION.md)에 남깁니다.
