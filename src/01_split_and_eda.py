"""60/20/20 층화 분할 후 Train으로 탐색 그래프 두 장을 만든다."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import (
    APPROVED,
    ENROLLED,
    EXCLUDED_COLUMNS,
    GRADE,
    RANDOM_STATE,
    SCHOLARSHIP,
    TARGET,
    add_first_semester_features,
    make_preprocessing_pipeline,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "figures"


def split_dataset():
    raw = pd.read_csv(DATA_DIR / "student_dropout.csv", sep=";")
    raw.columns = raw.columns.str.strip()

    # 처음 2차시와 같은 순서와 층화 기준으로 3,630명을 먼저 나눈다.
    usable = raw.loc[raw[TARGET].isin(["Dropout", "Graduate"])].drop_duplicates()
    usable = usable.drop(columns=EXCLUDED_COLUMNS)
    usable[TARGET] = usable[TARGET].map({"Graduate": 0, "Dropout": 1})

    train_valid, test = train_test_split(
        usable, test_size=0.20, stratify=usable[TARGET], random_state=RANDOM_STATE
    )
    train, valid = train_test_split(
        train_valid, test_size=0.25, stratify=train_valid[TARGET], random_state=RANDOM_STATE
    )
    # 저장 전에 행의 배정이 겹치거나 빠진 곳이 없는지만 검사한다.
    indices = train.index.append([valid.index, test.index])
    if not indices.is_unique or len(indices) != len(usable):
        raise RuntimeError("분할에서 중복 배정되었거나 빠진 행이 있습니다.")

    # 각 세트 안에서만 걸러내므로 학생의 최초 배정은 바뀌지 않는다.
    return tuple(exclude_automatic_warnings(split) for split in (train, valid, test))


def exclude_automatic_warnings(split):
    """신청 과목이 있고 이수 과목이 0개인 자동 학사경고 대상을 뺀다."""
    automatic_warning = split[ENROLLED].ge(1) & split[APPROVED].eq(0)
    return split.loc[~automatic_warning]


def save_dropout_chart(summary, title, xlabel, filename):
    labels = [f"{group}\nn={int(row['count']):,}" for group, row in summary.iterrows()]
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    bars = axis.bar(labels, summary["sum"] / summary["count"], color="#286080", width=0.65)
    axis.bar_label(bars, fmt=lambda rate: f"{rate:.1%}", padding=4)
    axis.set(title=title, xlabel=xlabel, ylabel="Observed dropout rate", ylim=(0, 1.10))
    axis.set_yticks([0, 0.25, 0.50, 0.75, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(axis="y", alpha=0.20)
    axis.set_axisbelow(True)
    fig.savefig(FIGURE_DIR / filename, dpi=160)
    plt.close(fig)


def create_train_figures(features, target):
    ratio_groups = pd.cut(
        features["approved_ratio_1st"],
        bins=[0, 0.25, 0.50, 0.75, 1, float("inf")],
        labels=["0%-25%", ">25%-50%", ">50%-75%", ">75%-100%", ">100%"],
        include_lowest=True,
    )
    ratio_groups = ratio_groups.cat.add_categories("No enrollment")
    ratio_groups = ratio_groups.mask(features["no_enrollment_1st"].eq(1), "No enrollment")
    ratio_summary = target.groupby(ratio_groups, observed=True).agg(["sum", "count"])

    scholarship_groups = features[SCHOLARSHIP].map({0: "No scholarship", 1: "Scholarship"})
    scholarship_summary = target.groupby(scholarship_groups).agg(["sum", "count"])

    FIGURE_DIR.mkdir(exist_ok=True)
    save_dropout_chart(
        ratio_summary, "Dropout by first-semester pass rate (Train)",
        "Passed / enrolled curricular units", "01_pass_rate_dropout.png",
    )
    save_dropout_chart(
        scholarship_summary, "Dropout by scholarship status (Train)",
        "Scholarship status", "02_scholarship_dropout.png",
    )

    for title, summary in [("이수율", ratio_summary), ("장학금", scholarship_summary)]:
        print(f"\n{title}별 중도 탈락 (Train)")
        for group, row in summary.iterrows():
            dropouts, count = int(row["sum"]), int(row["count"])
            print(f"{group}: {dropouts}/{count} ({dropouts / count:.2%})")


def main():
    train, valid, test = split_dataset()
    for name, split in [("train", train), ("valid", valid), ("test", test)]:
        split.to_csv(DATA_DIR / f"{name}.csv", index=False)

    train_x = train.drop(columns=TARGET)
    valid_x = valid.drop(columns=TARGET)
    train_features = add_first_semester_features(train_x)
    pipeline = make_preprocessing_pipeline()
    train_processed = pipeline.fit_transform(train_x)
    valid_processed = pipeline.transform(valid_x)

    print(f"분할 행 수: Train {len(train):,}, Valid {len(valid):,}, Test {len(test):,}")
    print(f"양성 비율: Train {train[TARGET].mean():.2%}, Valid {valid[TARGET].mean():.2%}")
    print(f"원본 입력 {train_x.shape[1]}열, 파생 후 {train_features.shape[1]}열")
    print(f"전처리 출력: Train {train_processed.shape}, Valid {valid_processed.shape}")
    print(f"Train 학습 입력 결측 셀: {int(train_x.isna().sum().sum())}")
    print(f"Train 이수 과목 수가 신청 수를 초과한 행: {int(train[APPROVED].gt(train[ENROLLED]).sum())}")
    print(f"Train 1학기 성적 0~20 범위 밖: {int((train[GRADE].notna() & ~train[GRADE].between(0, 20)).sum())}")
    create_train_figures(train_features, train[TARGET])


if __name__ == "__main__":
    main()
