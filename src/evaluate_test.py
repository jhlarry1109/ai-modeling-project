"""4차시에서 고정한 모델과 임계값으로 Test 최종 성적을 계산한다."""

import argparse
import json
import platform
from importlib.metadata import version
from math import isclose

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from plotting import use_korean_font
from preprocess import make_preprocessor
from schema import FEATURES, FIGURES, RANDOM_STATE, ROOT, TARGET
from train_compare import classification_metrics, human_rule


OUTPUTS = ROOT / "outputs"
PACKAGES = ("pandas", "numpy", "scikit-learn", "lightgbm", "matplotlib")


def select_error_cases(features, actual, scores, predicted):
    candidates = [
        ("FP", scores[actual.eq(0) & predicted], pd.Series.idxmax),
        ("FN", scores[actual.eq(1) & ~predicted], pd.Series.idxmin),
    ]
    selected = {}
    for case, probabilities, select in candidates:
        if not probabilities.empty:
            # 확률이 같으면 Test 파일에서 먼저 나온 행을 선택한다.
            selected[select(probabilities)] = case

    rows = features.loc[list(selected), FEATURES].copy()
    rows.insert(0, "failure_probability", scores.loc[rows.index])
    rows.insert(0, "actual", actual.loc[rows.index])
    rows.insert(0, "test_index", rows.index)
    rows.insert(0, "error_type", [selected[index] for index in rows.index])
    return rows


def save_confusion_matrix(metrics, threshold, korean):
    fig, axis = plt.subplots(figsize=(7.2, 5.4), layout="constrained")
    labels = [
        ["정상을 정상으로 판정", "헛경보"],
        ["놓친 고장", "고장 검출"],
    ] if korean else [
        ["Correct normal prediction", "False alarm"],
        ["Missed failure", "Detected failure"],
    ]
    cells = [["tn", "fp"], ["fn", "tp"]]
    for row, keys in enumerate(cells):
        row_total = sum(metrics[key] for key in keys)
        for column, key in enumerate(keys):
            count = metrics[key]
            share = count / row_total if row_total else 0
            correct = row == column
            axis.add_patch(Rectangle(
                (column - 0.48, row - 0.48), 0.96, 0.96,
                facecolor="#E4F2EE" if correct else "#FCEBDD",
            ))
            axis.text(column, row - 0.23, f"{labels[row][column]} ({key.upper()})",
                      ha="center", va="center", fontsize=12, color="#344054")
            axis.text(column, row + 0.02, f"{count:,}" + ("건" if korean else ""),
                      ha="center", va="center", fontsize=26, fontweight="bold",
                      color="#0D6753" if correct else "#924515")
            axis.text(column, row + 0.25, f"{share:.2%}",
                      ha="center", va="center", fontsize=12, color="#344054")

    classes = ["정상", "고장"] if korean else ["Normal", "Failure"]
    axis.set_xticks([0, 1], classes)
    axis.set_yticks([0, 1], classes)
    axis.set(
        xlim=(-0.5, 1.5), ylim=(1.5, -0.5),
        xlabel="예측 결과 (비율은 실제 등급별)" if korean else "Predicted label (percent by actual class)",
        ylabel="실제 결과" if korean else "Actual label",
        title=f"랜덤포레스트 Test 혼동행렬 (임계값 {threshold:.2f})" if korean
        else f"Random forest Test confusion matrix (threshold {threshold:.2f})",
    )
    axis.tick_params(length=0, pad=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.savefig(FIGURES / "confusion_matrix_test.png", dpi=160)
    plt.close(fig)


def verify_reproduction(results, reference):
    """환경 기록을 제외한 확정 설정과 성적이 원 평가와 같은지 검사한다."""
    for key in ("test_rows", "test_failures"):
        if results[key] != reference[key]:
            raise ValueError(f"재현 불일치: {key}")
    for key in ("name", "hyperparameters", "threshold"):
        if results["final_model"][key] != reference["final_model"][key]:
            raise ValueError(f"재현 설정 불일치: {key}")
    groups = [(results["final_model"]["metrics"], reference["final_model"]["metrics"])]
    groups.extend((results["baselines"][name], metrics)
                  for name, metrics in reference["baselines"].items())
    groups.append((results, {key: reference[key] for key in ("valid_f2", "test_minus_valid_f2")}))
    for actual, expected in groups:
        for key, value in expected.items():
            same = actual[key] is None if value is None else (
                actual[key] is not None and isclose(actual[key], value, rel_tol=1e-8, abs_tol=1e-9)
            )
            if not same:
                raise ValueError(f"재현 결과 불일치: {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true",
                        help="최종 평가 후 교차 재현용: 저장된 결과와 비교하며 파일을 덮어쓰지 않음")
    args = parser.parse_args()
    results_path = OUTPUTS / "test_results.json"
    if args.reproduce and not results_path.exists():
        raise SystemExit("교차 재현에는 저장된 최종 평가 결과가 필요합니다.")
    if not args.reproduce and results_path.exists():
        raise SystemExit("이미 최종 평가 결과가 저장되어 있습니다.")
    reference = json.loads(results_path.read_text(encoding="utf-8")) if args.reproduce else None

    spec = json.loads((OUTPUTS / "final_model_spec.json").read_text(encoding="utf-8"))
    params = spec["hyperparameters"]
    threshold = spec["threshold"]
    if (spec["model"], params["n_estimators"], params["random_state"], threshold) != (
        "Random forest", 200, RANDOM_STATE, 0.30,
    ):
        raise ValueError("4차시에서 확정한 모델 설정과 일치하지 않습니다.")
    valid_f2 = spec["valid_metrics"]["f2"]
    if reference is not None and (
        params != reference["final_model"]["hyperparameters"]
        or threshold != reference["final_model"]["threshold"]
        or valid_f2 != reference["valid_f2"]
    ):
        raise ValueError("확정된 설정이 변경되어 교차 재현할 수 없습니다.")
    environment = {
        "python": platform.python_version(),
        "libraries": {package: version(package) for package in PACKAGES},
    }
    if not args.reproduce:
        korean = use_korean_font()
        FIGURES.mkdir(parents=True, exist_ok=True)

    columns = [*FEATURES, TARGET]
    train = pd.read_csv(ROOT / "data" / "train.csv", usecols=columns)
    pipeline = Pipeline([
        ("preprocess", make_preprocessor(scale=False)),
        ("model", RandomForestClassifier(**params)),
    ])
    pipeline.fit(train[FEATURES], train[TARGET])

    test = pd.read_csv(ROOT / "data" / "test.csv", usecols=columns)
    features, actual = test[FEATURES], test[TARGET]
    scores = pd.Series(pipeline.predict_proba(features)[:, 1], index=test.index)
    predicted = scores.ge(threshold)
    model_metrics = classification_metrics(actual, predicted)
    model_metrics.update({
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, scores),
        # 3차시와 같은 Average Precision으로 PR-AUC를 기록한다.
        "pr_auc": average_precision_score(actual, scores),
        "accuracy": (model_metrics["tp"] + model_metrics["tn"]) / len(test),
    })
    baselines = {
        "No action": classification_metrics(actual, pd.Series(False, index=test.index)),
        "Human rule": classification_metrics(actual, human_rule(features)),
    }
    difference = model_metrics["f2"] - valid_f2
    results = {
        "test_rows": len(test),
        "test_failures": int(actual.sum()),
        "final_model": {
            "name": type(pipeline.named_steps["model"]).__name__,
            "hyperparameters": params,
            "threshold": threshold,
            "metrics": model_metrics,
        },
        "baselines": baselines,
        "valid_f2": valid_f2,
        "test_minus_valid_f2": difference,
        "environment": environment,
    }
    error_cases = select_error_cases(features, actual, scores, predicted)

    if args.reproduce:
        verify_reproduction(results, reference)
        print("교차 재현 일치: 확정 설정과 모든 평가 수치가 같습니다. 결과 파일은 변경하지 않았습니다.")
    else:
        with results_path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        error_cases.to_csv(OUTPUTS / "test_error_cases.csv", index=False)
        save_confusion_matrix(model_metrics, threshold, korean)

    table = pd.DataFrame.from_dict({"Random forest": model_metrics, **baselines}, orient="index")
    table = table[["f2", "recall", "precision", "f1", "roc_auc", "pr_auc", "accuracy",
                   "tp", "fp", "fn", "tn"]]
    table[["tp", "fp", "fn", "tn"]] = table[["tp", "fp", "fn", "tn"]].astype(int)
    print(f"Test {len(test):,}행 · 고장 {actual.sum():,}건 · 최종 임계값 {threshold:.2f}")
    print(table.to_string(na_rep="-", float_format=lambda value: f"{value:.4f}"))
    print(f"\nValid F2 {valid_f2:.4f} · Test − Valid {difference:+.4f}")
    print("\n오분류 사례 (Test 파일의 0부터 시작하는 행 인덱스)")
    print(error_cases.to_string(index=False))
    print(f"\nPython {environment['python']}")
    for package, package_version in environment["libraries"].items():
        print(f"{package}=={package_version}")


if __name__ == "__main__":
    main()
