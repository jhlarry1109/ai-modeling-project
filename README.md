# 스마트 공장 설비 고장 경보

UCI AI4I 2020 합성 데이터에서 작업 사이클별 센서값으로 해당 사이클의 고장 여부를 분류하는 A유형 프로젝트다. 생산라인 관리자가 경보를 보고 점검 여부를 결정한다. 미탐 비용이 더 크다고 보고 F2를 1순위로 삼았다. 실제 비용 금액을 측정한 것은 아니다.

[주제 카드](docs/topic_card.md) · [데이터 카드](docs/data_card.md) · [AI 활용 기록](ai_log.md)

## 환경과 1~4차시 재현

Python 3.13.2에서 확인했다. 아래 명령은 이 저장소의 루트(`src`, `data`, `outputs`가 있는 폴더)에서 실행한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/inspect_data.py
python src/prepare_data.py
python src/train_compare.py
python src/analyze_model.py
```

`prepare_data.py`는 random_state=42로 60/20/20 층화 분할하고 Train 탐색 그래프 두 장을 만든다. Test는 분할해서 저장한다. 전처리의 결측 대치·표준화·인코딩 범주는 Train에서만 학습한다. 식별자 2개와 고장 유형 5개를 제외하고 제품 등급과 센서 5개를 입력으로 사용한다. 극단적인 센서값은 고장 신호일 수 있어 일괄 삭제하지 않는다.

의존성은 `requirements.txt`에 고정했다. 수업 환경의 버전과 같은지는 별도로 확인해야 한다.

## 3차시: 기준선과 모델 비교

기준선은 모든 행을 정상으로 판정하는 '아무것도 안 함'과 사람 규칙이다. 사람 규칙은 `(공구 마모 ≥ 200분 AND 토크 ≥ 50 Nm) OR 토크 ≥ 65 Nm`일 때 경보한다. 규칙은 모델과 비교한 뒤 수정하지 않는다.

Train으로 학습한 네 모델을 같은 Valid에서 임계값 0.50으로 비교했다. 순위는 F2 내림차순, 동점이면 재현율 내림차순이다. PR-AUC 열은 Average Precision이다. 양성 예측이 없는 기준선의 정밀도는 `-`로 표시한다.

| 대상 | Valid F2 (임계값 0.50) |
| --- | ---: |
| LightGBM | 0.6487 |
| 결정트리 | 0.5804 |
| 랜덤포레스트 | 0.5663 |
| 사람 규칙 | 0.4207 |
| 로지스틱 회귀 | 0.2249 |
| 아무것도 안 함 | 0.0000 |

[전체 scoreboard.csv](outputs/scoreboard.csv). 아무것도 안 해도 정확도는 96.60%이므로 정확도만으로 고장 검출 성능을 판단하지 않았다.

## 4차시: 과적합과 최종 모델

LightGBM의 `max_depth`를 1~15의 아홉 설정으로 바꾸어 Train·Valid F2를 비교했다. 깊이 8 이상에서는 Train F2가 1.0000이지만 Valid는 약 0.63~0.66으로 차이가 났다. 이 그림은 LightGBM에 대한 과적합 실험이다.

기본 LightGBM, 깊이를 조정한 LightGBM, 랜덤포레스트에 대해 Valid 임계값 0.05~0.80을 0.05 간격으로 비교했다. F2, 재현율, 낮은 임계값 순으로 후보를 선택했다. 결과는 [깊이 실험](outputs/overfitting_depth.csv), [임계값 표](outputs/threshold_table.csv), [확정 사양](outputs/final_model_spec.json)에 있다.

최종 선택 근거는 다음과 같다.

1. 랜덤포레스트 200개 트리·임계값 0.30의 Valid F2가 0.7310으로 후보 중 가장 높았다.
2. 같은 랜덤포레스트의 임계값을 0.50에서 0.30으로 낮추면 미탐은 33→18건으로 줄고 헛경보는 2→20건으로 늘었다. 미탐을 더 중요하게 본 문제 정의와 연결된다.
3. 모델과 임계값은 Valid에서 결정한다. Test 결과를 보고 다시 선택하지 않는다.

깊이를 조정한 LightGBM의 최고 Valid F2는 임계값 0.20에서 0.7080이었다. 보고서에서 제시한 기준은 사람 규칙보다 높은 F2와 재현율 70% 이상이다. 선택한 랜덤포레스트의 Valid 재현율은 73.53%로 이 기준을 충족했다.

최종 랜덤포레스트의 순열 중요도는 각 열을 섞었을 때 Valid F2가 얼마나 감소하는지 10회 반복한 평균이다. 이는 모델의 분류 의존도이며 인과관계가 아니다. [중요도 CSV](outputs/feature_importance.csv)의 `lightgbm_gain`은 별도 LightGBM의 값이므로 구분한다.

| 입력 | 순열 중요도 (F2 감소량) |
| --- | ---: |
| 토크 | 0.3614 |
| 회전속도 | 0.2728 |
| 공기 온도 | 0.2147 |
| 공구 마모 시간 | 0.1534 |
| 공정 온도 | 0.0821 |
| 제품 등급 | 0.0723 |

## 보고서에 사용할 그림

| 그림 | 파일 |
| --- | --- |
| 그림 1: 토크별 고장률 | [eda_torque_failure.png](outputs/figures/eda_torque_failure.png) |
| 그림 2: 공구 마모별 고장률 | [eda_toolwear_failure.png](outputs/figures/eda_toolwear_failure.png) |
| 그림 3: 기준선·모델 순위표 | [scoreboard_valid.png](outputs/figures/scoreboard_valid.png) |
| 그림 4: Train·Valid 과적합 | [overfitting_depth.png](outputs/figures/overfitting_depth.png) |
| 추가: 최종 랜덤포레스트 임계값 | [threshold_tuning.png](outputs/figures/threshold_tuning.png) |
| 추가: 최종 모델 순열 중요도 | [feature_importance.png](outputs/figures/feature_importance.png) |

합성 자료의 무작위 분할에서 얻은 Valid 비교 결과다. 미래 생산 기간이나 다른 설비에서 같은 성능이 나오는지는 별도 검증이 필요하다.

## 출처

`data/raw/ai4i2020.csv`는 UCI에서 받은 원본 CSV다. [UCI AI4I 2020 데이터](https://doi.org/10.24432/C5HS5C) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
