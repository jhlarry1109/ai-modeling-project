"""4차시 깊이·임계값 비교와 특성 중요도 분석."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, fbeta_score, make_scorer
from sklearn.pipeline import Pipeline

from plotting import use_korean_font
from preprocess import make_preprocessor
from schema import CATEGORY, FEATURES, FIGURES, RANDOM_STATE, ROOT, TARGET
from train_compare import THRESHOLD, make_lightgbm, make_random_forest


DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 15]
THRESHOLDS = [percent / 100 for percent in range(5, 81, 5)]
OUTPUTS = ROOT / "outputs"
METRICS = ["f2", "recall", "precision", "tp", "fp", "fn"]
LIGHTGBM = "LightGBM"
FOREST = "Random forest"
DEFAULT = "default"
TUNED_DEPTH = "tuned_depth"


class AlertPipeline(Pipeline):
    threshold = THRESHOLD

    def predict(self, X):
        """순열 중요도에서도 최종 경보 임계값으로 판정한다."""
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def fit_pipeline(estimator, train_x, train_y):
    pipeline = AlertPipeline([
        ("preprocess", make_preprocessor(scale=False)),
        ("model", estimator),
    ])
    return pipeline.fit(train_x, train_y)


def compare_depths(train_x, train_y, valid_x, valid_y):
    rows = []
    pipelines = {}
    for depth in DEPTHS:
        pipeline = fit_pipeline(make_lightgbm(max_depth=depth), train_x, train_y)
        pipelines[depth] = pipeline
        rows.append({
            "max_depth": depth,
            "train_f2": fbeta_score(train_y, pipeline.predict(train_x), beta=2),
            "valid_f2": fbeta_score(valid_y, pipeline.predict(valid_x), beta=2),
        })
    table = pd.DataFrame(rows)
    # 동점이면 먼저 비교한 더 얕은 트리를 선택한다.
    best = table.loc[table["valid_f2"].idxmax()]
    return table, best, pipelines[int(best["max_depth"])]


def compare_thresholds(candidates, valid_x, valid_y):
    rows = []
    for (model, setting), pipeline in candidates.items():
        scores = pipeline.predict_proba(valid_x)[:, 1]
        for threshold in THRESHOLDS:
            predicted = scores >= threshold
            _, fp, fn, tp = confusion_matrix(valid_y, predicted, labels=[0, 1]).ravel()
            rows.append({
                "model": model,
                "setting": setting,
                "max_depth": pipeline.named_steps["model"].max_depth,
                "threshold": threshold,
                "f2": fbeta_score(valid_y, predicted, beta=2),
                "recall": tp / (tp + fn),
                "precision": tp / (tp + fp) if tp + fp else None,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            })
    table = pd.DataFrame(rows)
    table["max_depth"] = table["max_depth"].astype("Int64")
    # F2가 같으면 재현율이 높은 쪽, 재현율도 같으면 낮은 임계값을 택한다.
    ranked = table.sort_values(
        ["f2", "recall", "threshold"], ascending=[False, False, True],
    )
    return table, ranked.drop_duplicates("model")


def get_feature_importance(final_pipeline, lightgbm_pipeline, valid_x, valid_y):
    booster = lightgbm_pipeline.named_steps["model"].booster_
    encoded_gain = pd.Series(
        booster.feature_importance(importance_type="gain"), index=booster.feature_name(),
    )
    # 품질 등급의 원-핫 열을 합산해 원본 변수 단위의 순열 중요도와 맞춘다.
    type_gain = encoded_gain[encoded_gain.index.str.startswith(f"{CATEGORY}_")].sum()
    gain = pd.concat([pd.Series({CATEGORY: type_gain}), encoded_gain.reindex(FEATURES[1:])])
    permuted = permutation_importance(
        final_pipeline, valid_x, valid_y,
        scoring=make_scorer(fbeta_score, beta=2),
        n_repeats=10, random_state=RANDOM_STATE,
    )
    return pd.DataFrame({
        "feature": FEATURES,
        "lightgbm_gain": gain.reindex(FEATURES).to_numpy(),
        "permutation_f2_mean": permuted.importances_mean,
        "permutation_f2_std": permuted.importances_std,
    }).sort_values("permutation_f2_mean", ascending=False, ignore_index=True)


def save_plot(fig, filename):
    fig.savefig(FIGURES / filename, dpi=160)
    plt.close(fig)


def plot_depths(table, best, korean):
    fig, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    axis.plot(table["max_depth"], table["train_f2"], "o-", label="Train", color="#286080")
    axis.plot(table["max_depth"], table["valid_f2"], "o-", label="Valid", color="#C3753E")
    point = (int(best["max_depth"]), best["valid_f2"])
    axis.scatter(*point, color="#883C28", zorder=3)
    axis.annotate(
        f"Valid {point[1]:.4f}\nmax_depth = {point[0]}", point,
        xytext=(-8, -17), textcoords="offset points", ha="right", va="top", color="#883C28",
    )
    axis.set(
        title="트리 깊이에 따른 LightGBM 성능" if korean else "LightGBM scores by tree depth",
        xlabel="max_depth", ylabel="F2-score", xticks=DEPTHS, ylim=(0, 1.05),
    )
    axis.grid(axis="y", color="#DDE3E8")
    axis.legend(loc="lower right", frameon=False)
    save_plot(fig, "overfitting_depth.png")


def plot_thresholds(table, best, korean):
    rows = table.loc[table["model"].eq(best["model"]) & table["setting"].eq(best["setting"])]
    fig, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for metric, label, color in [
        ("precision", "Precision", "#6A55A0"),
        ("recall", "Recall", "#C3753E"),
        ("f2", "F2-score", "#286080"),
    ]:
        axis.plot(rows["threshold"], rows[metric], "o-", label=label, color=color)
    threshold, score = best["threshold"], best["f2"]
    axis.axvline(threshold, color="#526075", linestyle="--", linewidth=1)
    axis.scatter(threshold, score, color="#286080", zorder=3)
    axis.annotate(
        f"{threshold:.2f}  (F2 {score:.4f})", (threshold, score),
        xytext=(8, -19), textcoords="offset points", va="top",
    )
    setting = "기본 설정" if korean else "default setting"
    if best["setting"] == TUNED_DEPTH:
        setting = f"max_depth = {int(best['max_depth'])}"
    axis.set(
        title=f"{best['model']} 임계값 비교 (Valid, {setting})" if korean
        else f"{best['model']} threshold sweep (Valid, {setting})",
        xlabel="경보 임계값" if korean else "Alert threshold",
        ylabel="점수" if korean else "Score", ylim=(0, 1.05),
    )
    axis.set_xticks(THRESHOLDS, [f"{value:.2f}" for value in THRESHOLDS])
    axis.grid(axis="y", color="#DDE3E8")
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    save_plot(fig, "threshold_tuning.png")


def plot_importance(table, final, korean):
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.barh(
        table["feature"], table["permutation_f2_mean"], xerr=table["permutation_f2_std"],
        color="#286080", capsize=3,
    )
    axis.invert_yaxis()
    axis.axvline(0, color="#526075", linewidth=1)
    subtitle = f"{final['model']}, {final['threshold']:.2f}"
    axis.set(
        title=f"Valid 순열 중요도 ({subtitle})" if korean
        else f"Valid permutation importance ({subtitle})",
        xlabel="변수를 섞었을 때의 F2 감소량 (평균 ± 표준편차)" if korean
        else "Decrease in F2 after shuffling (mean ± standard deviation)",
    )
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#DDE3E8")
    save_plot(fig, "feature_importance.png")


def main():
    columns = [*FEATURES, TARGET]
    train = pd.read_csv(ROOT / "data" / "train.csv", usecols=columns)
    valid = pd.read_csv(ROOT / "data" / "valid.csv", usecols=columns)
    train_x, train_y = train[FEATURES], train[TARGET]
    valid_x, valid_y = valid[FEATURES], valid[TARGET]

    depths, best_depth, depth_pipeline = compare_depths(train_x, train_y, valid_x, valid_y)
    candidates = {
        (LIGHTGBM, DEFAULT): fit_pipeline(make_lightgbm(), train_x, train_y),
        (LIGHTGBM, TUNED_DEPTH): depth_pipeline,
        (FOREST, DEFAULT): fit_pipeline(make_random_forest(), train_x, train_y),
    }
    thresholds, best_by_model = compare_thresholds(candidates, valid_x, valid_y)
    final = best_by_model.iloc[0]
    best_lightgbm = best_by_model.loc[best_by_model["model"].eq(LIGHTGBM)].iloc[0]
    final_pipeline = candidates[(final["model"], final["setting"])]
    final_pipeline.threshold = float(final["threshold"])
    lightgbm_pipeline = candidates[(LIGHTGBM, best_lightgbm["setting"])]
    importance = get_feature_importance(final_pipeline, lightgbm_pipeline, valid_x, valid_y)
    spec = {
        "model": final["model"],
        "setting": final["setting"],
        "hyperparameters": final_pipeline.named_steps["model"].get_params(),
        "threshold": final_pipeline.threshold,
        "valid_metrics": final[METRICS].to_dict(),
    }

    FIGURES.mkdir(parents=True, exist_ok=True)
    for table, name in [
        (depths, "overfitting_depth"),
        (thresholds, "threshold_table"),
        (importance, "feature_importance"),
    ]:
        table.to_csv(OUTPUTS / f"{name}.csv", index=False, float_format="%.9f")
    (OUTPUTS / "final_model_spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )

    korean = use_korean_font()
    plot_depths(depths, best_depth, korean)
    plot_thresholds(thresholds, final, korean)
    plot_importance(importance, final, korean)

    print(f"기본 임계값 {THRESHOLD:.2f}에서 깊이별 Train·Valid F2")
    print(depths.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\n모델별 최적 임계값과 Valid 성능")
    print(best_by_model[["model", "setting", "max_depth", "threshold", *METRICS]].to_string(
        index=False, float_format=lambda value: f"{value:.4f}",
    ))
    print(f"\n특성 중요도 (gain: LightGBM {best_lightgbm['setting']}, 순열: {final['model']})")
    print(importance.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
