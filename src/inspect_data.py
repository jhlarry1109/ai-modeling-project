"""1차시에 필요한 원본 구성과 고장 유형 플래그의 교차표를 출력한다."""

import pandas as pd

from schema import FAILURE_MODE_COLUMNS, ID_COLUMNS, RAW_DATA, RAW_NAMES, SENSORS, TARGET


def print_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


def print_audit(raw):
    data = raw.rename(columns=RAW_NAMES)
    failed = data[TARGET].eq(1)
    print("# AI4I 2020 설비 고장 데이터 카드")
    print("\nUCI의 합성 공정 데이터다. 원본에는 작업 사이클별 제품 등급, 센서값, 고장 여부가 들어 있다. [UCI 데이터](https://doi.org/10.24432/C5HS5C) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")
    print("\n## 원본 점검\n")
    print_table(["항목", "실측값"], [
        ("행·열", f"{len(raw):,}행·{raw.shape[1]}열"),
        ("결측 셀", f"{raw.isna().sum().sum():,}개"),
        ("완전 중복", f"{raw.duplicated().sum():,}행"),
        ("고장", f"{failed.sum():,}/{len(raw):,}건 ({failed.mean():.2%})"),
        ("정상", f"{(~failed).sum():,}/{len(raw):,}건 ({(~failed).mean():.2%})"),
    ])
    print("\n## 열과 자료형\n")
    roles = {col: "식별자" for col in ID_COLUMNS}
    roles.update({col: "사후 고장 유형" for col in FAILURE_MODE_COLUMNS})
    roles[TARGET] = "정답"
    print_table(["원본 열", "코드 열", "pandas 자료형", "역할"], [
        (original, clean, raw[original].dtype, roles.get(clean, "입력"))
        for original, clean in RAW_NAMES.items()
    ])

    print("\n## 제품 등급별 고장 건수\n")
    print_table(["등급", "고장/전체", "고장률"], [
        (grade, f"{group[TARGET].sum():,}/{len(group):,}", f"{group[TARGET].mean():.2%}")
        for grade, group in data.groupby("type")
    ])

    print("\n## 센서 분포와 이상값 후보\n")
    print("`Q1−1.5×IQR` 미만 또는 `Q3+1.5×IQR` 초과를 이상값 후보로 세었다. 고장 신호가 포함될 수 있어 일괄 삭제하지 않는다.\n")
    print_table(["센서", "최솟값", "중앙값", "평균", "최댓값", "IQR 이상값 후보"], [
        sensor_summary(data[col], col) for col in SENSORS
    ])

    any_mode = data[FAILURE_MODE_COLUMNS].eq(1).any(axis=1)
    rnf = data["rnf"].eq(1)
    print("\n## 고장 유형 열과 정답의 교차표\n")
    print_table(["고장 유형 열", "정상(0)", "고장(1)", "합계"], [
        ("5개 중 하나 이상 1", int((any_mode & ~failed).sum()), int((any_mode & failed).sum()), int(any_mode.sum())),
        ("5개 모두 0", int((~any_mode & ~failed).sum()), int((~any_mode & failed).sum()), int((~any_mode).sum())),
        ("RNF=1", int((rnf & ~failed).sum()), int((rnf & failed).sum()), int(rnf.sum())),
        ("RNF=0", int((~rnf & ~failed).sum()), int((~rnf & failed).sum()), int((~rnf).sum())),
    ])
    print("\n플래그와 정답이 엇갈린 사례가 있다. 다섯 플래그는 고장 유형을 직접 기록하고 경보 전 센서 입력으로 주어지지 않으므로 모두 제외한다. RNF는 다섯 유형 중 하나다.")


def sensor_summary(series, name):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    candidates = (series.lt(q1 - 1.5 * iqr) | series.gt(q3 + 1.5 * iqr)).sum()
    return (name, f"{series.min():.2f}", f"{series.median():.2f}",
            f"{series.mean():.2f}", f"{series.max():.2f}", f"{candidates:,}개")


if __name__ == "__main__":
    print_audit(pd.read_csv(RAW_DATA))
