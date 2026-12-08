# 스마트 공장 설비 고장 경보

UCI AI4I 2020 합성 데이터에서 작업 사이클별 센서값으로 해당 사이클의 고장 여부를 분류한다. [주제 카드](docs/topic_card.md)와 [데이터 카드](docs/data_card.md)에 문제 정의와 실측값을 정리했다.

## 실행

Python 3.13.2에서 확인했다. 저장소 루트에서 아래 명령을 실행한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/inspect_data.py
python src/prepare_data.py
```

`prepare_data.py`는 60/20/20 층화 분할과 Train 탐색 그래프 두 장을 만든다. Test는 분할해서 저장한다.

## 출처

`data/raw/ai4i2020.csv`는 UCI에서 받은 원본 CSV다. [UCI AI4I 2020 데이터](https://doi.org/10.24432/C5HS5C) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
