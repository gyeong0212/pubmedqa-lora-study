# PubMedQA 단일 Hold-out 학습·최종 테스트 v1

이 디렉터리는 기존 `src/`와 분리된 v1 구현이다. 학습과 검증에는
`pubmedqa_official/data/pqal_fold3/`의 stratified `train_set.json` 450개와
`dev_set.json` 50개만 사용한다. LoRA와 Full fine-tuning은 같은 분할과 공통
조건을 사용하며 max sequence length는 2048이다.

각 epoch 직후 checkpoint와 `epoch_results_v1/epoch_XX_evaluation_v1.json`을
저장한다. 이 파일에는 지표, 기록 시각, epoch 시간, 누적 시간이 포함된다.
최고 Accuracy에서 0.02 이내인 epoch 중 Macro-F1이 가장 높은 checkpoint를
선택하고, 동률이면 가장 낮은 클래스 F1이 더 높은 checkpoint를 선택한다.

각 방식의 seed/LR 6개 학습이 끝나면 seed 3개의 validation 평균 Macro-F1을
우선하여 learning rate 하나를 선택한다. 그 전까지 final test 파일을 읽지 않는다.
선택된 LR의 seed별 best checkpoint 3개만
`pubmedqa_official/data/test_set.json` 500개에 적용한다. seed별 결과 외에 세 모델의
yes/no/maybe logit을 seed별 softmax 확률로 변환한 뒤, 세 확률 벡터를 산술
평균한 soft-voting 결과도 저장한다. `--method all
--run-grid`에서는 LoRA와 Full fine-tuning의 12개 학습 및 모델 선택이 모두 끝난
뒤 최종 테스트를 시작한다.

기존 run 또는 최종 테스트 디렉터리가 있으면 덮어쓰지 않고 중단한다.

## 실행 명령

프로젝트 루트에서 실행한다. 전체 자동 절차는 다음 명령이다.

```bash
python src2/train_v1.py --method all --run-grid
```

방식 하나의 6개 조합과 최종 테스트만 실행할 수도 있다.

```bash
python src2/train_v1.py --method lora --run-grid
python src2/train_v1.py --method full --run-grid
```

단일 조합 명령은 학습·검증까지만 수행한다. LR 선택에 필요한 6개 결과가 없으므로
최종 테스트는 실행하지 않는다.

```bash
python src2/train_v1.py --method lora --seed 42 --learning-rate 1e-5
python src2/train_v1.py --method full --seed 42 --learning-rate 1e-5
```

## 출력 구조

```text
output2/
└── v1/
    ├── data_split_manifest_v1.json
    ├── lora/
    │   ├── runs/
    │   ├── best_checkpoints/
    │   ├── validation_summary/
    │   ├── test_individual/
    │   └── test_soft_voting/
    ├── full_finetuning/
    │   ├── runs/
    │   ├── best_checkpoints/
    │   ├── validation_summary/
    │   ├── test_individual/
    │   └── test_soft_voting/
    └── comparison/
        └── final_test_comparison_v1.json
```

`best_checkpoints/`에는 선택된 LR의 seed 42/43/44 best checkpoint를 가리키는
상대 심볼릭 링크와 manifest가 생성된다. 실제 checkpoint는 각 `runs/` 아래에
보존되므로 Full fine-tuning 가중치를 중복 복사하지 않는다.
