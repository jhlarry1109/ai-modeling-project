"""공식 CSV의 전체 규모와 원본 데이터 상태를 확인한다."""

from pathlib import Path

import pandas as pd


def main():
    raw_path = Path(__file__).resolve().parents[1] / "data" / "student_dropout.csv"
    raw = pd.read_csv(raw_path, sep=";")
    raw.columns = raw.columns.str.strip()
    confirmed = raw.loc[raw["Target"].isin(["Dropout", "Graduate"])]

    print(f"원본 행/열: {raw.shape[0]:,}/{raw.shape[1]}")
    print("원본 열:", ", ".join(raw.columns))
    print("정답 분포:", raw["Target"].value_counts(dropna=False).to_dict())
    print(f"원본 결측 셀: {int(raw.isna().sum().sum()):,}")
    print(f"원본 완전 중복: {int(raw.duplicated().sum()):,}")
    print(f"확정 자료 완전 중복: {int(confirmed.duplicated().sum()):,}")
    dropout = confirmed["Target"].eq("Dropout")
    print(f"확정 자료: {len(confirmed):,}행, 중도 탈락 {int(dropout.sum()):,}명 ({dropout.mean():.2%})")
    for payment, group in confirmed.groupby("Tuition fees up to date"):
        dropouts = group["Target"].eq("Dropout")
        print(f"등록금 납부 여부 {payment}: {int(dropouts.sum()):,}/{len(group):,} ({dropouts.mean():.2%})")


if __name__ == "__main__":
    main()
