# 1학기 기록으로 대학생 중도 탈락 위험군 조기 선별하기

1학기 종강 직후 대학 학생지원센터가 상담할 상위 10%를 정하는 이진 분류 프로젝트다. 문제와 오판 비용은 [주제 카드](topic_card.md)에 정리했다. [AI 활용 기록](ai_log.md)에서 실험 전 예상과 실제 결과를 확인할 수 있다.

## 1차시 원본 점검 재현

검증 환경은 Python 3.13.2다. 저장소 루트에서 실행한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/00_inspect_data.py
```

## 데이터 출처

`data/student_dropout.csv`는 UCI 공식 ZIP의 `data.csv`를 파일명만 바꿔 보관한 것이다. 저자는 Valentim Realinho, Mónica Vieira Martins, Jorge Machado, Luís M. T. Baptista다. 데이터는 CC BY 4.0이며 원본 출처를 표시했다.

- [UCI Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89)
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [데이터 설명 논문](https://doi.org/10.3390/data7110146)
