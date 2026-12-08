"""누수 열을 제거하고 분할한 뒤 Train으로 탐색 그래프를 만든다."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from sklearn.model_selection import train_test_split

from plotting import use_korean_font
from preprocess import make_preprocessor
from schema import FEATURES, FIGURES, RANDOM_STATE, RAW_DATA, RAW_NAMES, ROOT, SENSORS, TARGET


def split_data(raw):
    renamed = raw.rename(columns=RAW_NAMES, errors="raise")
    # 허용한 입력 6열과 정답만 남긴다.
    model_data = renamed.loc[:, [*FEATURES, TARGET]]
    train_valid, test = train_test_split(
        model_data, test_size=0.20, random_state=RANDOM_STATE, stratify=model_data[TARGET],
    )
    train, valid = train_test_split(
        train_valid, test_size=0.25, random_state=RANDOM_STATE, stratify=train_valid[TARGET],
    )
    source_indices = train.index.append([valid.index, test.index])
    if len(source_indices) != len(model_data) or not source_indices.is_unique:
        raise RuntimeError("누락되거나 여러 세트에 배정된 원본 행이 있습니다.")
    return train, valid, test


def verify_train_preprocessor(train_x, valid_x):
    for name, scale in (("선형", True), ("트리", False)):
        preprocessor = make_preprocessor(scale=scale)
        train_encoded = preprocessor.fit_transform(train_x)
        valid_encoded = preprocessor.transform(valid_x)
        sensors = preprocessor.named_steps["columns"].named_transformers_["sensor"]
        fitted_medians = pd.Series(sensors.named_steps["impute"].statistics_, index=SENSORS)
        pd.testing.assert_series_equal(fitted_medians, train_x[SENSORS].median())
        assert train_encoded.columns.equals(valid_encoded.columns)
        print(f"{name}용 전처리 {train_encoded.shape[1]}열: {', '.join(train_encoded.columns)}")


def plot_failure_rates(train, sensor, boundaries, korean_title, english_title, filename, korean):
    labels = [
        f"{left}–<{right}" if right != float("inf") else f"≥{left}"
        for left, right in zip(boundaries, boundaries[1:])
    ]
    bins = pd.cut(train[sensor], bins=boundaries, labels=labels, right=False)
    summary = train[TARGET].groupby(bins, observed=True).agg(failures="sum", count="size")
    rates = summary["failures"] / summary["count"]

    fig, axis = plt.subplots(figsize=(9, 4.7), layout="constrained")
    bars = axis.bar(summary.index, rates, color="#286080", width=0.68)
    axis.bar_label(
        bars,
        labels=[f"{rate:.1%}\n({row.failures}/{row.count})" for rate, row in zip(rates, summary.itertuples())],
        padding=5,
    )
    title = korean_title if korean else english_title
    axis.set(
        title=f"{title} (Train)",
        ylabel="고장률" if korean else "Failure rate",
        ylim=(0, max(0.12, rates.max() * 1.23)),
    )
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.grid(axis="y", color="#DDE3E8")
    axis.set_axisbelow(True)
    fig.savefig(FIGURES / filename, dpi=160)
    plt.close(fig)

    print(f"\n{title} | 구간 | 고장/전체 | 고장률")
    for (label, row), rate in zip(summary.iterrows(), rates):
        print(f"{label} | {row.failures}/{row['count']} | {rate:.2%}")


def main():
    train, valid, test = split_data(pd.read_csv(RAW_DATA))
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        split.to_csv(ROOT / "data" / f"{name}.csv", index=False)
    for name, frame in (("Train", train), ("Valid", valid)):
        print(f"{name}: {len(frame):,}행, 고장 {frame[TARGET].sum():,}건 ({frame[TARGET].mean():.2%})")
    print(f"Test: {len(test):,}행")

    verify_train_preprocessor(train[FEATURES], valid[FEATURES])
    FIGURES.mkdir(parents=True, exist_ok=True)
    korean = use_korean_font()
    plot_failure_rates(
        train, "torque_nm", [0, 20, 30, 40, 50, 60, 65, float("inf")],
        "토크 구간별 고장률 (Nm)", "Failure rate by torque range (Nm)", "eda_torque_failure.png", korean,
    )
    plot_failure_rates(
        train, "tool_wear_min", [0, 50, 100, 150, 200, 225, 250, float("inf")],
        "공구 마모 시간별 고장률 (분)", "Failure rate by tool wear (min)", "eda_toolwear_failure.png", korean,
    )


if __name__ == "__main__":
    main()
