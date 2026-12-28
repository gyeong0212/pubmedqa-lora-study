# PubMedQA v6: v4 + ContextDrop

v6은 기존 v4를 기준선으로 그대로 재사용하고, 새로 학습하는 모델에는
ContextDrop과 Jensen–Shannon consistency loss만 추가한다. 기존 v1–v5 코드,
checkpoint 및 결과는 읽기 전용이며 새 결과는 `output2/v6/`에만 기록한다.

## v4와 동일한 부분

- Full-vocabulary one-token cross-entropy
- Label smoothing `0.02` (`0.98` target, 다른 두 class token에 각각 `0.01`)
- Class weights `yes=1.0 / no=1.0 / maybe=1.5`
- 동일한 프롬프트, class token, 고정 450/50 split
- Seed `42/43/44`, LR `1e-5/2e-5`, 최대 4 epoch
- Batch `1`, gradient accumulation `8`, warmup `23`, BF16
- AdamW, linear scheduler, weight decay `0.01`, max length `2048`
- 동일한 checkpoint 및 LR 선택 기준

## v4와 다른 부분

- 학습 샘플에서 확률 `0.3`으로 비결론 context 최대 하나 제거
- `CONTEXTS`와 대응 `LABELS`를 항상 함께 제거
- RESULT/CONCLUSION/FINDING 계열 section 보호
- Full view와 Dropped view 각각에 v4 classification loss 적용
- 두 view의 raw 3-class 확률에 Jensen–Shannon consistency loss 적용
- Consistency 가중치 `0.2`
- Validation/test에서는 항상 전체 문맥 사용

ContextDrop이 적용되지 않은 샘플은 두 번째 forward를 수행하지 않는다.

## 학습 조합

```text
LoRA/Full 2개 × LR 2개 × Seed 3개 = 총 12회
```

각 실행은 4 epoch이며, 기존 v4는 다시 학습하지 않는다. 모든 12회가 완료된
후 validation으로 LR/checkpoint를 선택하고 test 및 seed soft voting을 실행한다.

## 파일

- `config_v6.py`: v6 경로와 v4-compatible 학습 설정
- `data_v6.py`: 고정 split, token 검사, ContextDrop 및 collator
- `train_v6.py`: 12회 grid, 선택, 최종 테스트, soft voting, 강건성 평가
- `compare_v6.py`: v4-v6 및 LoRA-Full 비교 보고서
- `verify_v6.py`: 실제 학습 전 소규모 검증
- `requirements_v6.txt`: 필요 패키지

## 전체 자동 실행

```bash
mkdir -p output2/v6
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
python -u src2/train_v6.py \
  --method all --experiment all --run-grid --run-test --resume \
  2>&1 | tee output2/v6/training_all_v6.log
```

`--resume`은 검증된 완료 조합을 건너뛰고 미완료 checkpoint부터 재개한다.
학습 없이 preflight만 실행하려면 `python src2/verify_v6.py`를 사용한다.
