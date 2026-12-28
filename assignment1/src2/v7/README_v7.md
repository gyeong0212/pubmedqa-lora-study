# PubMedQA v7: q/v-only LoRA

v7은 v4 LoRA의 대조 실험이다. v4의 데이터, prompt, loss, 하이퍼파라미터,
검증 및 checkpoint 선택 규칙을 그대로 유지하면서 LoRA 적용 대상을
`q_proj`, `v_proj` 두 모듈로만 제한한다. Full fine-tuning은 지원하지 않는다.

## v4와 같은 설정

- 모델: `Qwen/Qwen2.5-1.5B-Instruct`
- 고정 train/validation: v1의 450/50 PMID 분할 재사용
- 최종 test: 공식 test 500개
- seed: `42`, `43`, `44`
- learning rate 후보: `1e-5`, `2e-5`
- epoch: 4 (early stopping 없음)
- batch size: 1, gradient accumulation: 8
- full-vocabulary one-token cross-entropy
- label smoothing: 0.02
- class weight: yes=1.0, no=1.0, maybe=1.5
- LoRA: r=16, alpha=32, dropout=0.05, bias=none

## v4에서 바뀐 설정

- LoRA target: `q_proj`, `v_proj`만 사용
- 산출물 경로: `output2/v7/`
- LoRA 전용 6회 실행(seed 3 × learning rate 2)

## 실행

학습만 실행하면 validation 기준 학습률 선택 결과까지 생성한다.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
python -u src2/v7/train_v7.py --run-grid
```

6회 학습 후 최종 test까지 연속으로 실행하려면 다음을 사용한다.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
python -u src2/v7/train_v7.py --run-grid --run-test
```

중단된 실행은 `--resume`을 추가해 재개한다. 이미 6회 학습이 완료된 뒤
test 단계만 실행하려면 다음 명령을 사용한다.

```bash
CUDA_VISIBLE_DEVICES=0 python -u src2/v7/train_v7.py --test-only --resume
```

이 코드는 기존 결과를 덮어쓰지 않는다. 학습과 평가는 사용자가 위 명령을
직접 실행할 때만 시작된다.
