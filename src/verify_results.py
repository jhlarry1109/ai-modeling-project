"""Test를 열지 않고 저장된 집계와 확정 설정을 독립 계산으로 검산한다."""

import csv
import json
from math import isclose

from schema import ROOT


def verify_metrics(metrics):
    tp, fp, fn, tn = (metrics[key] for key in ("tp", "fp", "fn", "tn"))
    expected = {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f2": 5 * tp / (5 * tp + 4 * fn + fp) if 5 * tp + 4 * fn + fp else 0.0,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
    }
    for key, value in expected.items():
        if key not in metrics:
            continue
        actual = metrics[key]
        same = actual is None if value is None else (
            actual is not None and isclose(actual, value, abs_tol=1e-8, rel_tol=1e-8)
        )
        if not same:
            raise ValueError(f"집계 검산 불일치: {key}")
    return expected


def main():
    outputs = ROOT / "outputs"
    results = json.loads((outputs / "test_results.json").read_text(encoding="utf-8"))
    spec = json.loads((outputs / "final_model_spec.json").read_text(encoding="utf-8"))
    model = results["final_model"]
    if spec["hyperparameters"] != model["hyperparameters"] or spec["threshold"] != model["threshold"]:
        raise ValueError("확정 모델 설정과 저장된 평가 설정이 다릅니다.")
    values = verify_metrics(model["metrics"])
    for key, value in values.items():
        print(f"최종 Test {key}: {value:.9f} · 사칙연산 검산 일치")
    for name, metrics in results["baselines"].items():
        verify_metrics(metrics)
        print(f"Test 기준선 {name}: 검산 일치")
    with (outputs / "scoreboard.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        metrics = {key: int(row[key]) for key in ("tp", "fp", "fn", "tn")}
        metrics.update({key: None if row[key] == "-" else float(row[key])
                        for key in ("precision", "recall", "f2", "accuracy")})
        verify_metrics(metrics)
    print(f"Valid 순위표 {len(rows)}행 검산 일치 · Test CSV 열람 및 파일 변경 없음")


if __name__ == "__main__":
    main()
