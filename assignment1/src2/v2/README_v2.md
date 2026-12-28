# PubMedQA label smoothing 실험 v2

v2는 기존 v1 파일과 결과를 변경하지 않고, LoRA와 Full fine-tuning 양쪽에
label smoothing `0.05`를 동일하게 추가한 독립 실험이다. 그 밖의 모델, 데이터,
seed, learning rate, batch, epoch, optimizer 및 LoRA 설정은 v1과 동일하게 유지한다.

## 데이터와 출력

- 학습/검증: `pubmedqa_official/data/pqal_fold3`의 450/50
- 분할: `output2/v1/data_split_manifest_v1.json`의 PMID와 순서를 강제 재사용
- 최종 테스트: `pubmedqa_official/data/test_set.json` 500개
- 새 출력: `output2/v2/`만 사용

테스트 데이터는 학습, checkpoint 선택 또는 learning-rate 선택에 사용하지 않는다.
두 방식의 grid와 validation 기반 선택이 완료된 후에만 테스트를 읽는다.

## Loss

프롬프트와 padding label은 `-100`으로 마스킹하고 Assistant의 정답 토큰과 응답
종료 토큰만 학습한다. 학습 중 각 유효 completion token에 label smoothing 0.05를
적용한 뒤, 샘플의 정답 클래스에 따라 yes/no 1.0, maybe 1.5를 곱한다.

```text
loss = Σ(sample_weight × valid_token × smoothed_token_loss)
       / Σ(sample_weight × valid_token)
```

검증 loss는 label smoothing과 클래스 가중치가 없는 일반 token cross-entropy이며,
검증/테스트 클래스 확률에도 두 요소를 다시 적용하지 않는다. LoRA와 Full
fine-tuning은 같은 custom Trainer loss 구현을 공유한다.

## 실행

프로젝트 루트에서 GPU 한 장만 노출하여 실행한다. BF16 지원 GPU가 필요하다.

LoRA 전체 grid, LR 선택 및 최종 테스트:

```bash
CUDA_VISIBLE_DEVICES=0 python -u src2/train_v2.py --method lora --run-grid
```

Full fine-tuning 전체 grid, LR 선택 및 최종 테스트:

```bash
CUDA_VISIBLE_DEVICES=0 python -u src2/train_v2.py --method full --run-grid
```

두 방식을 순차 실행하고 v1-v2 비교까지 생성:

```bash
CUDA_VISIBLE_DEVICES=0 python -u src2/train_v2.py --method all --run-grid
```

중단된 checkpoint부터 재개하고 완료 run은 건너뛰기:

```bash
CUDA_VISIBLE_DEVICES=0 python -u src2/train_v2.py --method all --run-grid --resume
```

완료 checkpoint를 이용한 테스트만 실행:

```bash
CUDA_VISIBLE_DEVICES=0 python -u src2/train_v2.py --method all --test-only --resume
```

v1-v2 비교 파일만 생성:

```bash
python src2/train_v2.py --compare-only
```

비교 파일이 이미 완전하게 생성돼 있다면 검증하며 재사용:

```bash
python src2/train_v2.py --compare-only --resume
```

## 패키지

기존 프로젝트와 동일하게 Python 3.11, PyTorch, Transformers, PEFT, Datasets,
NumPy가 필요하다. 별도 신규 패키지는 필요하지 않다.

## 주요 출력

```text
output2/v2/
├── data_split_manifest_v2.json
├── lora/
│   ├── runs/
│   ├── best_checkpoints/
│   ├── validation_summary/
│   ├── test_individual/
│   └── test_soft_voting/
├── full_finetuning/
│   └── ...
└── comparison/
    ├── final_test_comparison_v2.json
    ├── v1_vs_v2_metrics.json
    ├── v1_vs_v2_metrics.csv
    └── v1_vs_v2_summary.txt
```

각 run의 `epoch_results_v2/`에는 train/validation loss, 모든 F1, confusion matrix,
실제/예측 클래스 수, gradient norm, LR, optimizer step, GPU peak memory와 누적 시간이
epoch별 JSON으로 즉시 저장된다.
