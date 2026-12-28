# 데이터와 외부 자원

- 모델: `Qwen/Qwen2.5-1.5B-Instruct` (Hugging Face에서 각 모델의 이용 조건 확인)
- 데이터: [공식 PubMedQA 저장소](https://github.com/pubmedqa/pubmedqa)
- PQA-L: 공식 train/dev fold와 test 500개 사용
- 실험 1·2: fold3, 실험 3: fold0
- split manifest: `assignment1/output2/v1/data_split_manifest_v1.json`

공식 데이터셋 checkout은 Git 추적에서 제외합니다. `python scripts/prepare_data.py`로 준비할 수 있습니다. 공식 데이터셋의 출처·라이선스는 다운로드한 upstream 저장소를 따르며, 본 저장소가 소유권을 주장하지 않습니다.

`assignment1/train_set_with_pqaa_maybe50.json`은 기존 train 450개와 PQA-A 기반 재구성 maybe 50개입니다. `train_set_with_pqaa_maybe50_yes50_no50.json`은 후속 150개 균형 보강 코드에 필요하여 함께 보존했습니다. 재구성 질문·라벨은 공식 전문가 정답과 구분합니다. 구성 기준은 보고서 1 부록과 split manifest를 참조하세요. 독립적인 정답 검수는 이루어지지 않았습니다.

기본 450개와 추가 표본은 manifest의 PMID로 구분할 수 있습니다. train/dev/test 중복 여부와 보고서의 클래스 분포를 검증했습니다. 질문 재구성의 생성 과정을 자동 재현하는 스크립트는 보존되어 있지 않아 입력 JSON 자체를 제공합니다.
