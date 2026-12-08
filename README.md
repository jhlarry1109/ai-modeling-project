# 1학기 기록으로 대학생 중도 탈락 위험군 조기 선별하기

1학기 종강 직후 전 과목 미이수 학생을 자동 학사경고로 선별한 뒤, 대학 학생지원센터가 남은 학생의 상위 10%에서 상담 대상을 정하는 이진 분류 프로젝트다. 문제와 오판 비용은 [주제 카드](topic_card.md)에 정리했다. [AI 활용 기록](ai_log.md)에서 실험 전 예상과 실제 결과를 확인할 수 있다.

## 1~3차시 재현

검증 환경은 Python 3.13.2다. 저장소 루트에서 실행한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/00_inspect_data.py
python src/01_split_and_eda.py
python src/02_train_and_compare.py
```

2차시 스크립트는 결과가 확정된 3,630명의 최초 60/20/20 층화 분할을 재현한다. 각 세트에서 자동 학사경고 대상(1학기 신청 과목이 1개 이상이고 이수 과목이 0개)을 제외한 뒤 `data/train.csv`, `data/valid.csv`, `data/test.csv`와 Train 탐색 그래프 2개를 만든다. 수강을 신청하지 않은 학생은 이진 파생 열로 표시한다.

Train에서 전처리 파이프라인을 적합하고 Valid를 변환한다. Test 파일은 5차시 최종 판정까지 보관한다. 실측 수치, 제외 열, 두 그래프와 해석은 [데이터 카드](data_card.md)에 있다.

3차시 스크립트는 두 기준선과 네 모델을 Valid에서 비교하고 [순위표](scoreboard.csv)와 [비교 그래프](figures/03_valid_model_comparison.png)를 저장한다.

- 사람 규칙은 수강 신청 학생에게 적용한다. 이수율 70% 미만 또는 미이수 2과목 이상이면 충족한다. 순위는 규칙 충족 여부, 이수율 오름차순, 1학기 평균 성적 오름차순이다. 정밀도·재현율·F1과 ROC-AUC는 규칙 충족 여부로 구한다.
- 모델의 정밀도·재현율·F1은 중도 탈락 예측 확률 0.50 이상을 양성으로 두고 계산한다. ROC-AUC는 예측 확률을 사용한다. 상위 10% 인원은 전체 평가 인원의 10%를 올림한 64명이다. 확률 동률은 Valid의 행 순서를 유지한다.
- 아무것도 안 함의 양성 예측은 0건으로 정밀도는 `-`다. 예산별 지표는 Valid 양성 비율을 무작위 선별의 기댓값으로 기록한다.
- 순위는 Precision@상위 10% 기준이다. 동점은 공동 순위로 적고, 표에서는 ROC-AUC가 높은 행을 위에 놓는다.

## 데이터 출처

`data/student_dropout.csv`는 UCI 공식 ZIP의 `data.csv`를 파일명만 바꿔 보관한 것이다. 저자는 Valentim Realinho, Mónica Vieira Martins, Jorge Machado, Luís M. T. Baptista다. 데이터는 CC BY 4.0이며 원본 출처를 표시했다.

- [UCI Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89)
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [데이터 설명 논문](https://doi.org/10.3390/data7110146)
