"""기준선 두 개와 모델 네 개를 동일한 Valid에서 평가한다."""

from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from baselines import rank_human_rule
from preprocessing import RANDOM_STATE, TARGET, make_preprocessing_pipeline


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_METRIC = "precision_at_top_10pct"


def evaluate(name, actual, predicted, auc_scores, ranked_index, top_count):
    """고정 판정의 지표와 예산 한도에서의 지표를 함께 기록한다."""
    if ranked_index is None:
        # 무작위로 K명을 고를 때 적중 비율의 기댓값은 Valid의 양성 비율이다.
        top_precision = precision_at_50 = actual.mean()
    else:
        top_precision = actual.loc[ranked_index[:top_count]].mean()
        precision_at_50 = actual.loc[ranked_index[:50]].mean()

    return {
        "model": name,
        "precision": precision_score(actual, predicted) if predicted.any() else None,
        "recall": recall_score(actual, predicted),
        "f1": f1_score(actual, predicted),
        "roc_auc": roc_auc_score(actual, auc_scores),
        PRIMARY_METRIC: top_precision,
        "precision_at_50": precision_at_50,
    }


def compare(train, valid):
    train_x = train.drop(columns=TARGET)
    train_y = train[TARGET]
    valid_x = valid.drop(columns=TARGET)
    valid_y = valid[TARGET]
    top_count = ceil(len(valid_y) * 0.10)

    no_action = pd.Series(0, index=valid_y.index)
    human_ranked = rank_human_rule(valid_x)
    human_predicted = human_ranked["rule_match"].reindex(valid_y.index)
    rows = [
        evaluate("No action", valid_y, no_action, no_action, None, top_count),
        evaluate(
            "Human rule", valid_y, human_predicted, human_predicted,
            human_ranked.index, top_count,
        ),
    ]

    models = [
        ("Logistic regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("Decision tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ("Random forest", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ("LightGBM", LGBMClassifier(random_state=RANDOM_STATE, n_jobs=1, verbosity=-1)),
    ]
    for name, model in models:
        pipeline = Pipeline([
            ("preprocess", make_preprocessing_pipeline()),
            ("model", model),
        ])
        pipeline.fit(train_x, train_y)
        scores = pd.Series(pipeline.predict_proba(valid_x)[:, 1], index=valid_y.index)
        predicted = scores.ge(0.50)
        # 예측 확률이 같으면 Valid CSV의 원래 행 순서를 유지한다.
        ranked_index = scores.sort_values(ascending=False, kind="stable").index
        rows.append(evaluate(name, valid_y, predicted, scores, ranked_index, top_count))

    scoreboard = pd.DataFrame(rows).sort_values([PRIMARY_METRIC, "roc_auc"], ascending=False)
    ranks = scoreboard[PRIMARY_METRIC].rank(method="min", ascending=False).astype(int)
    scoreboard.insert(0, "rank", ranks)
    return scoreboard, top_count


def save_comparison_chart(scoreboard, figure_path):
    positions = range(len(scoreboard))
    figure, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    top_bars = axis.barh(
        [position - 0.18 for position in positions],
        scoreboard[PRIMARY_METRIC],
        height=0.34,
        label="Precision@Top 10%",
        color="#286080",
    )
    auc_bars = axis.barh(
        [position + 0.18 for position in positions],
        scoreboard["roc_auc"],
        height=0.34,
        label="ROC-AUC",
        color="#D08042",
    )
    axis.bar_label(top_bars, fmt="%.3f", padding=4)
    axis.bar_label(auc_bars, fmt="%.3f", padding=4)
    labels = scoreboard["model"].replace({"No action": "No action (random top-K)"})
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set(title="Baseline and model comparison (Valid)", xlabel="Score", xlim=(0, 1.10))
    axis.grid(axis="x", alpha=0.20)
    axis.set_axisbelow(True)
    axis.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncols=2, frameon=False)
    figure_path.parent.mkdir(exist_ok=True)
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    valid = pd.read_csv(ROOT / "data" / "valid.csv")
    scoreboard, top_count = compare(train, valid)
    scoreboard.to_csv(ROOT / "scoreboard.csv", index=False, na_rep="-", float_format="%.9f")
    save_comparison_chart(scoreboard, ROOT / "figures" / "03_valid_model_comparison.png")
    print(f"Valid {len(valid):,}명, 상위 10%의 선별 인원 {top_count}명")
    print(scoreboard.to_string(index=False, na_rep="-", float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
