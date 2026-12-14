# 프로젝트 규칙

## 목표와 지표

- 목표는 스마트 공장의 센서 5개와 제품 등급으로 현재 작업 사이클의 고장을 경보할 수 있는지 확인하는 것이다.
- 1순위는 F2-score(beta=2)다. 미탐의 비용이 더 크므로 정밀도보다 재현율에 더 큰 비중을 둔다.
- 보조 지표는 정밀도, 재현율, F1, ROC-AUC, PR-AUC(Average Precision), 정확도다.

## 실행 규칙

- `data/test.csv`는 내가 '최종 판정'이라고 말하기 전까지 읽거나 평가하지 않는다. 분할 시 Test에는 행을 배정하고 저장하며, 행 수만 출력한다.
- `Pipeline`과 `ColumnTransformer`를 사용한다. 결측 대치 값, 스케일링 값, 인코딩 범주를 구하는 fit은 Train에만 적용한다.
- 분할과 모델에 `random_state=42`를 고정한다. 비교 결과는 `outputs/scoreboard.csv`에 대상별 한 줄씩 저장한다.
- 코드를 실행하기 전에 할 일을 3줄로 설명한다. 각 차시의 실험 전 예상은 `ai_log.md`에 기록한다.
- 주석과 설명은 고등학생이 이해할 수 있는 한국어로 쓴다. 요청하지 않은 모델이나 라이브러리를 추가하지 않는다.

## 데이터와 누수 차단

- 원본은 UCI AI4I 2020(id=601)의 `data/raw/ai4i2020.csv`다. 정답은 `Machine failure`(1=고장, 0=정상)다.
- 식별자 `UDI`, `Product ID`와 고장 유형 열 `TWF`, `HDF`, `PWF`, `OSF`, `RNF`를 제외한다.
- 입력은 `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]` 여섯 열이다.
- LightGBM 특수문자 문제를 피하도록 `type`, `air_temp_k`, `process_temp_k`, `rotational_speed_rpm`, `torque_nm`, `tool_wear_min`, `machine_failure`처럼 소문자와 밑줄로 열 이름을 표준화한다.
- 정답으로 층화해 Train/Valid/Test를 60/20/20으로 나눈다. 탐색 그래프는 Train으로 만든다.

## 3차시 비교 대상

- 기준선 1은 모든 행을 정상(0)으로 예측한다. 정밀도는 분모가 0이므로 `-`로 표시한다.
- 기준선 2는 `(tool_wear_min >= 200 and torque_nm >= 50) or (torque_nm >= 65)`일 때 고장(1)으로 경보한다.
- 로지스틱 회귀, 결정트리, 랜덤포레스트, LightGBM을 Train으로 학습하고 Valid에서 임계값 0.50으로 비교한다. 순위는 F2 내림차순, 동점이면 재현율 내림차순으로 정한다.


## 4~6차시와 기록 구분

- 4차시는 LightGBM 깊이별 Train·Valid F2와 세 후보의 임계값을 비교한다. 최종 사양은 `outputs/final_model_spec.json`에 기록한다.
- 최종 후보는 랜덤포레스트 200개 트리·임계값 0.30이다. Test 결과를 본 뒤 후보나 임계값을 다시 선택하지 않는다.
- `verify_results.py`는 저장된 집계만 검산하고 Test CSV를 열지 않는다.
- `evaluate_test.py --reproduce`는 최종 판정 후 짝의 별도 사본에서 확정 설정을 재현할 때만 사용한다. 원 평가 결과는 덮어쓰지 않으며 재튜닝에 쓰지 않는다.
- AI가 한 검산과 학생이 직접 한 검증을 구분한다. 학생 관점 문장은 확인용 초안으로 표시하고, 실제 학생 확인 날짜와 행동을 대신 만들어 기록하지 않는다.
- 실행 전 예상과 결과를 본 뒤의 해석을 구분한다. 과거 실험의 예상을 소급해서 추가하지 않는다.
