"""두 기준선과 네 모델을 동일한 Valid 데이터에서 비교한다."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, fbeta_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from plotting import use_korean_font
from preprocess import make_preprocessor
from schema import FEATURES, FIGURES, RANDOM_STATE, ROOT, TARGET


THRESHOLD = 0.50


def make_random_forest():
    return RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)


def make_lightgbm(**params):
    return LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=1, **params)


def human_rule(features):
    torque = features["torque_nm"]
    wear = features["tool_wear_min"]
    return (wear.ge(200) & torque.ge(50)) | torque.ge(65)


def classification_metrics(actual, predicted):
    tn, fp, fn, tp = map(int, confusion_matrix(actual, predicted, labels=[0, 1]).ravel())
    return {
        "f2": fbeta_score(actual, predicted, beta=2, zero_division=0),
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "precision": tp / (tp + fp) if tp + fp else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def evaluate(model, actual, scores):
    predicted = scores >= THRESHOLD
    metrics = classification_metrics(actual, predicted)
    return {
        "model": model,
        "f2": metrics["f2"],
        "recall": metrics["recall"],
        "precision": metrics["precision"],
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, scores),
        # PR-AUC는 계단형 정밀도-재현율 면적인 Average Precision으로 기록한다.
        "pr_auc": average_precision_score(actual, scores),
        "accuracy": (metrics["tp"] + metrics["tn"]) / len(actual),
        **{key: metrics[key] for key in ("tp", "fp", "fn", "tn")},
    }


def compare(train, valid):
    train_x = train[FEATURES]
    valid_x = valid[FEATURES]
    train_y = train[TARGET]
    valid_y = valid[TARGET]
    rows = [
        evaluate("No action", valid_y, pd.Series(0, index=valid.index)),
        evaluate("Human rule", valid_y, human_rule(valid_x)),
    ]
    models = [
        ("Logistic regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), True),
        ("Decision tree", DecisionTreeClassifier(random_state=RANDOM_STATE), False),
        ("Random forest", make_random_forest(), False),
        ("LightGBM", make_lightgbm(), False),
    ]
    for name, estimator, scale in models:
        pipeline = Pipeline([
            ("preprocess", make_preprocessor(scale=scale)),
            ("model", estimator),
        ])
        pipeline.fit(train_x, train_y)
        scores = pipeline.predict_proba(valid_x)[:, 1]
        rows.append(evaluate(name, valid_y, scores))

    scoreboard = pd.DataFrame(rows).sort_values(["f2", "recall"], ascending=False, ignore_index=True)
    scoreboard.insert(0, "rank", range(1, len(scoreboard) + 1))
    return scoreboard


def save_scoreboard_plot(scoreboard):
    korean = use_korean_font()
    short_names = {
        "No action": "아무것도\n안 함",
        "Human rule": "사람 규칙",
        "Logistic regression": "로지스틱\n회귀",
        "Decision tree": "결정트리",
        "Random forest": "랜덤포레스트",
        "LightGBM": "LightGBM",
    } if korean else {"Logistic regression": "Logistic\nregression"}
    labels = scoreboard["model"].replace(short_names)
    positions = range(len(scoreboard))
    fig, axis = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    f2 = axis.bar([i - 0.18 for i in positions], scoreboard["f2"], width=0.34, color="#286080", label="F2-score")
    recall = axis.bar(
        [i + 0.18 for i in positions], scoreboard["recall"], width=0.34,
        color="#C3753E", label="재현율" if korean else "Recall",
    )
    axis.bar_label(f2, fmt="%.3f", padding=4)
    axis.bar_label(recall, fmt="%.3f", padding=4)
    axis.set_xticks(positions, labels)
    axis.set(
        title="설비 고장 경보 기준선과 모델 비교 (Valid)" if korean else "Failure alert model comparison (Valid)",
        ylabel="점수" if korean else "Score",
        ylim=(0, 1.08),
    )
    axis.grid(axis="y", color="#DDE3E8")
    axis.set_axisbelow(True)
    axis.legend(loc="upper right", frameon=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "scoreboard_valid.png", dpi=160)
    plt.close(fig)


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    valid = pd.read_csv(ROOT / "data" / "valid.csv")
    scoreboard = compare(train, valid)
    save_scoreboard_plot(scoreboard)
    scoreboard.to_csv(ROOT / "outputs" / "scoreboard.csv", index=False, na_rep="-", float_format="%.9f")
    print(f"Valid {len(valid):,}행, 실제 고장 {valid[TARGET].sum():,}건, 임계값 {THRESHOLD:.2f}")
    print(scoreboard.to_string(index=False, na_rep="-", float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
