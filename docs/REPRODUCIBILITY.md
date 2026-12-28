# 실행 방법

## 환경·데이터 준비

저장소 루트에서 실행합니다. Python 3.11 계열과 BF16 지원 CUDA GPU를 사용한 코드입니다. `requirements.txt`는 로컬 Assignment2 환경에서 확인한 설치 버전이며 새 환경 설치·전체 GPU 학습까지 검증한 lockfile은 아닙니다. GPU와 OS에 맞는 PyTorch 설치가 필요할 수 있습니다.

```bash
pip install -r requirements.txt
python scripts/prepare_data.py
```

이미 공식 데이터가 있으면 `python scripts/prepare_data.py --source /path/to/pubmedqa`로 로컬 복사할 수 있습니다. 다운로드된 데이터는 Git에서 제외됩니다.

## 기존 결과 읽기·그림 생성 (학습 불필요)

```bash
python scripts/build_summaries.py
python assignment2/src2/plot_sweep_by_learning_rate.py
python assignment2/src2/plot_sweep_module_summary.py
python assignment2/src2/plot_sweep_parameter_efficiency.py
python assignment2/src2/plot_performance_comparison.py
python assignment2/src/visualize_v11_comparison.py --svg-only
```

직접 구현 비교 스크립트는 SVG·표를 생성합니다. PNG 변환에 사용할 외부 도구가 없는 환경에서는 SVG·표를 사용하세요. 기존 보고서 그림도 함께 보존했습니다.

## 실험 1: 미세조정 비교·보강

```bash
cd assignment1
export V11_OUTPUT_ROOT="$PWD/runs/v11"
export PQAA_OUTPUT_ROOT="$PWD/runs/add_v11"
python src2/v11/baseline_v11.py
python src2/v11/train_v11.py --method all --run-grid --run-test
python src2/add_v11/train_add_v11.py --method all --run-grid --run-test
```

가중치는 포함하지 않았으므로 `--test-only`만으로 재평가할 수 없습니다. 위 명령은 `runs/`에 새 결과를 저장하므로 보존된 기록과 충돌하지 않습니다. `output2/v1/data_split_manifest_v1.json`은 유지해야 합니다. `--resume`도 재개할 가중치가 있을 때만 사용합니다. 섹션 제거 분석은 학습한 Full FT checkpoint가 있어야 실행할 수 있습니다.

이전·후속 코드도 같은 assignment1 루트에서 실행합니다. 당시 설정·결과는 `output2`와 [실험 목록](EXPERIMENTS.md)을 확인하세요. 특히 v8의 점진 학습과 distillation은 선행 checkpoint/teacher target 생성이 필요합니다. 코드를 보존했다고 모든 후속 실험을 단독 명령으로 재현할 수 있는 것은 아닙니다.

## 실험 2: 직접 구현 LoRA

```bash
cd assignment2
export DIRECT_LORA_OUTPUT_ROOT="$PWD/runs/v11_direct_lora"
python -m src.v11_direct_experiment --train
python -m src.v11_direct_experiment --test
```

3개 seed를 학습한 뒤 평가합니다. 위 명령은 새 결과를 `runs/`에 저장합니다. PEFT 비교군은 실험 1의 v11 결과를 공유합니다. 비교 그림의 기본 입력은 동봉한 과거 결과이므로 새 결과를 비교하려면 그림 코드의 입력 경로를 지정해야 합니다.

## 실험 3: 144개 탐색

```bash
cd assignment2
python src2/train_sweep.py --dry-run
python src2/train_sweep.py --output-root runs/sweep
python src2/evaluate_zeroshot.py --model-id Qwen/Qwen2.5-1.5B-Instruct --output-dir runs/zero-shot
python src2/train_full.py --learning-rate 1e-5 --output-dir runs/full_lr1e-5
python src2/train_full.py --learning-rate 2e-5 --output-dir runs/full_lr2e-5
python src2/train_full.py --learning-rate 3e-5 --output-dir runs/full_lr3e-5
```

이미 results.json이 있는 sweep 실험은 건너뜁니다. 위처럼 별도 output-root를 사용하면 보존된 결과와 분리해서 재학습할 수 있습니다.

그림 생성의 기본 입력은 동봉한 `checkpoints2` 결과입니다. 새 실험의 그림을 만들려면 해당 결과 경로로 입력을 변경하세요.
