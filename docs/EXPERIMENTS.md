# Assignment1 실험 목록

수치는 [CSV](../results/assignment1_experiment_summary.csv)의 원본 파일 경로로 추적할 수 있습니다.

| 코드 | 실험 내용 | 보존된 test 지표 파일 수 |
|---|---|---:|
| [add_v11](../assignment1/src2/add_v11/) | 보고서의 Maybe 50개 보강 | 8 |
| [add_v11_balanced](../assignment1/src2/add_v11_balanced/) | 후속 yes/no/maybe 각 50개 보강 (원본 코드를 별도 보존) | 4 |
| [distill_focus_v11](../assignment1/src2/distill_focus_v11/) | Distillation 대상 조정 | 0 |
| [distill_v11](../assignment1/src2/distill_v11/) | Teacher distillation | 0 |
| [v1](../assignment1/src2/v1/) | 초기 hold-out 기준 실험 | 8 |
| [v10](../assignment1/src2/v10/) | Layer-wise learning rate | 8 |
| [v11](../assignment1/src2/v11/) | 보고서의 PEFT/Full FT 기준 실험 | 9 |
| [v11_lr_swap](../assignment1/src2/v11_lr_swap/) | LoRA/Full FT 학습률 교환 | 8 |
| [v11_qkvo](../assignment1/src2/v11_qkvo/) | q/k/v/o 적용 | 4 |
| [v12](../assignment1/src2/v12/) | MLP-only LoRA | 4 |
| [v13](../assignment1/src2/v13/) | Attention+MLP hybrid | 4 |
| [v13_distill](../assignment1/src2/v13_distill/) | Hybrid LoRA distillation | 4 |
| [v2](../assignment1/src2/v2/) | Label smoothing | 0 |
| [v3](../assignment1/src2/v3/) | 정답 토큰 위치의 손실 | 0 |
| [v4](../assignment1/src2/v4/) | 전체 vocabulary의 한 토큰 손실 | 8 |
| [v5](../assignment1/src2/v5/) | Restricted CE와 auxiliary loss (결과 폴더: v5_auxiliary) | 8 |
| [v6](../assignment1/src2/v6/) | ContextDrop | 8 |
| [v7](../assignment1/src2/v7/) | 전체 vocabulary 한 토큰 학습 | 4 |
| [v8](../assignment1/src2/v8/) | v7에서 down_proj 점진 학습 | 4 |
| [v9](../assignment1/src2/v9/) | q/v/o 동시 학습 | 4 |

0은 보존된 test 지표 파일을 찾지 못했다는 뜻이며, 학습 실패나 미실행으로 단정하지 않습니다.

추가 결과 폴더(가중치 1.5, question-only, 선택 규칙 등)도 output2에 보존했습니다. 현재 코드 기본값이 당시 조건과 다를 수 있으므로 run_config와 함께 해석하세요.

후속 실험의 지표는 조건이 서로 다르므로 동일 조건의 순위표로 해석하지 않습니다. 중단된 실험은 최종 성능으로 제시하지 않습니다.
