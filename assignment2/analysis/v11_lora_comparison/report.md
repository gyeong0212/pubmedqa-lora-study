# 직접 구현 LoRA와 PEFT v11 비교

![성능 비교](performance_comparison.png)

직접 구현과 PEFT의 3-seed 평균 Accuracy는 모두 0.7187이다. 직접 구현의 평균 Macro F1은 0.5244, PEFT는 0.5182이다. Soft-voting에서는 직접 구현이 Accuracy 0.712, Macro F1 0.5260, PEFT가 Accuracy 0.724, Macro F1 0.5358이다.

## 클래스별 F1

| Class | Test support | Non-library F1 | PyTorch (PEFT) F1 | Non-library − PEFT |
|---|---:|---:|---:|---:|
| yes | 276 | 0.7879 | 0.7953 | -0.0074 |
| no | 169 | 0.6979 | 0.7168 | -0.0188 |
| maybe | 55 | 0.0923 | 0.0952 | -0.0029 |


## 오분류 경향

![혼동행렬](confusion_matrices.png)


- 직접 구현 모델의 가장 큰 문제는 `maybe` 판별이다. maybe 55개 중 3개만 맞혔고, 38개를 yes, 14개를 no로 예측했다.
- no→yes 오분류는 직접 구현 46개, PEFT 42개로 직접 구현에서 4개 많다.
- yes→no 오분류는 두 모델 모두 39개로 동일하다.
- maybe 정답 행의 혼동 양상은 두 모델이 완전히 같다: yes 38개, no 14개, maybe 3개.
- 따라서 앙상블 Accuracy 차이의 주원인은 maybe가 아니라 yes/no 경계, 특히 no를 yes로 판단하는 경향이다.
- 클래스 불균형(train maybe 49개)과 보수적인 learning rate에서 maybe=1.5 가중치만으로는 소수 클래스를 충분히 학습하지 못했다.
