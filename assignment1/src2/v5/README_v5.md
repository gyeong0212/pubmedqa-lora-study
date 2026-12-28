# PubMedQA v5 학습·평가

v5는 `Qwen/Qwen2.5-1.5B-Instruct`를 고정 450/50 hold-out으로 학습하는 독립 구현이다. 기존 v1/v2/v3/v4 코드와 결과는 읽기만 하며, 새 산출물은 모두 `output2/v5/`에 생성한다.

## 핵심 설계

- 학습/검증: `pubmedqa_official/data/pqal_fold3/{train_set,dev_set}.json`
- 고정 분할: `output2/v1/data_split_manifest_v1.json`의 PMID 순서를 그대로 재사용
- 최종 테스트: `pubmedqa_official/data/test_set.json`의 500개 샘플
- 입력 필드: `QUESTION`, `CONTEXTS`, 문맥별 `LABELS`
- 정답: `final_decision`의 `yes`, `no`, `maybe`
- loss: 정답 위치 하나에서 전체 vocabulary를 분모로 사용하는 one-token cross-entropy
- prompt, EOS, padding은 `-100`으로 두어 loss에서 제외
- 학습 시 class weight는 `yes=1.0`, `no=1.0`, `maybe=1.5`; batch size 1에서도 상쇄되지 않으며 validation/test에는 미적용
- label smoothing은 `0.02`로 고정하고, smoothing 질량은 `yes/no/maybe` 세 token 사이에만 분배
- 학습 중 `maybe`와 `non-maybe(yes/no)`를 구분하는 binary auxiliary loss를 두 방식에 동일하게 추가
- 전체 sample loss는 `기본 loss + 0.25 × auxiliary loss`이며, auxiliary loss는 validation/test에 미적용
- LoRA와 Full fine-tuning 각각 seed 3 × learning rate 2 = 6회, 총 12회
- 모든 실행은 4 epoch를 완료하며 early stopping을 사용하지 않음

학습 전 실제 chat template에서 세 라벨이 각각 정확히 한 token인지 확인한다. 라벨이 여러 token이거나 앞 공백/문맥에 따른 token ID가 달라지면 학습을 중단한다. 확인된 ID와 진단 정보는 각 run의 `label_token_ids_v5.json`에 저장된다.

## 필요한 패키지

Python 3.11 환경에서 다음 패키지가 필요하다.

```bash
pip install torch transformers datasets peft accelerate numpy
```

CUDA가 활성화된 BF16 지원 GPU 한 장만 노출해야 한다. `transformers`는 현재 프로젝트 환경처럼 `TrainingArguments(eval_strategy=...)`를 지원하는 버전이어야 한다.

## 전체 자동 실행

프로젝트 루트에서 실행한다.

```bash
mkdir -p output2/v5
run_tag=$(date +%Y%m%d_%H%M%S)
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
python -u src2/train_v5.py --method all --run-grid --run-test \
2>&1 | tee "output2/v5/training_all_v5_${run_tag}.log"
```

이 명령은 12개 학습 완료 여부를 확인한 후에만 validation 집계, 방식별 LR 선택, seed별 최종 테스트, soft voting 및 비교 리포트 생성을 실행한다. 테스트를 이용해 설정이나 checkpoint를 다시 고르지 않는다.

중단 후에는 완료된 run을 건너뛰고 마지막 Trainer checkpoint부터 이어간다.

```bash
run_tag=$(date +%Y%m%d_%H%M%S)
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
python -u src2/train_v5.py --method all --run-grid --run-test --resume \
2>&1 | tee "output2/v5/training_resume_v5_${run_tag}.log"
```

이미 12개 학습이 끝난 상태에서 테스트 이후 단계만 실행하려면 다음을 사용한다.

```bash
CUDA_VISIBLE_DEVICES=0 python -u src2/train_v5.py --method all --test-only --resume
```

비교 파일만 다시 확인·생성하려면 다음을 사용한다. 기존 파일 내용이 다르면 덮어쓰지 않고 오류가 난다.

```bash
python src2/train_v5.py --method all --compare-only
```

## 코드 파일

- `config_v5.py`: v5 경로, 하이퍼파라미터, run 이름
- `data_v5.py`: 고정 분할 로드, prompt, token 검증, class-token-only 인코딩/배치 구성
- `train_v5.py`: 12개 학습, epoch 기록, checkpoint·LR 선택, 테스트와 soft voting
- `compare_v5.py`: v5 LoRA/Full 및 v1/v2/v3/v4/v5 비교 결과 생성

## 주요 출력

각 방식의 `runs/`와 `checkpoints/` 아래 run 이름에는 seed, LR, smoothing이 모두 들어간다. 예: `v5_seed42_lr1e-5_ls0p02`.

- `runs/.../epoch_results_v5/`: epoch별 JSON
- `runs/.../epoch_metrics_v5.csv`: epoch별 CSV
- `runs/.../training_summary_v5.json`: 설정, 선택 근거, 시간, 메모리, 파라미터 수
- `validation_summary/`: 두 LR별 validation soft voting과 최종 설정 선택 근거
- `best_checkpoints/`: 선택 checkpoint를 가리키는 symbolic link와 manifest
- `test_individual/`: seed별 예측·logit·확률·지표·추론 시간
- `test_soft_voting/`: 세 seed 확률 평균 예측과 지표
- `comparison/`: LoRA/Full 비교 및 v1/v2/v3/v4/v5 비교 JSON/CSV/요약

출력 함수는 기존 경로의 내용이 다를 경우 덮어쓰지 않고 중단한다. 재실행 시 `--resume`을 명시해야 완료 run과 테스트 산출물을 재사용할 수 있다.
