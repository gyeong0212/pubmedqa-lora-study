# 포트폴리오 정리 검증

2026-12-28, 별도 `portfolio/pubmedqa-study` 작업 브랜치에서 확인했습니다. 원본 assignment1/assignment2 작업 파일은 보존했습니다.

실행한 검증:

- Python 3.11 문법 검사 및 형제 config/data/train 모듈의 import 경로 확인
- v11·add_v11의 seed 42/43/44, LoRA·Full FT 총 12개 설정과 보존된 run_config 대조
- 복원한 보강 데이터: train/dev/test=500/50/500, train yes/no/maybe=249/152/99
- 공식 10개 fold 각각 450/50, test 500개 및 분할 간 PMID 중복 검사
- 144개 sweep 조합의 유일성 및 CSV의 Accuracy/Macro F1을 각 results.json과 대조
- sweep dry-run 및 Full FT learning-rate CLI 확인
- 학습률별 4개 그림, 모듈 요약, 파라미터 효율, baseline 비교 그림 생성
- 직접 구현·PEFT의 SVG, 클래스별 표, 오류 분석 생성
- 모델 가중치·optimizer·토크나이저·다운로드 데이터의 업로드 제외 확인

반복 검증:

```bash
python scripts/build_summaries.py
python scripts/verify_portfolio.py
```

확인한 오류와 수정:

- add_v11의 후속 150개 보강 설정을 제출 실험의 Maybe 50개 설정으로 복원
- 원본 후속 150개 코드는 add_v11_balanced에 보존
- v1/v2/v3/v4/v6의 프로젝트 루트 계산 수정
- v1 폴더에 있던 train_v2.py를 config/data가 있는 v2 폴더로 이동
- 직접 구현 결과 경로를 프로젝트 루트 기준으로 변경
- Full FT 학습률 CLI 및 별도 재실행 출력 경로 지원
- 그림 생성 코드의 Python 3.11 f-string 문법 오류 수정, 선택적인 SVG-only 실행 지원

전체 GPU 학습·teacher target 재생성·가중치 기반 test 재평가는 수행하지 않았습니다. 기존 실험 수치의 일반화나 통계적 유의성을 새로 검증한 것은 아닙니다. 의존성 파일은 로컬 설치 버전의 스냅샷이며 새 환경 설치는 별도 확인이 필요합니다.
