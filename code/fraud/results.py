"""Reconstruct validation ROC-AUC offline or calculate the counts from private predictions."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/fraud"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


BASE = read("2026-11-06-baseline.json")
TUNED = read("2026-11-06-tuning-stopped.json")["best_completed_model"]
RECORDED = {
    "Logistic regression": BASE["models"]["logistic_regression"]["validation_auc"],
    "CatBoost": BASE["models"]["catboost"]["validation_auc"],
    "Spline logistic regression": read("2026-11-06-spline.json")["validation_auc"],
    "LightGBM": TUNED["validation_auc"],
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def count_pairs(y, scores):
    import numpy as np

    if (
        scores.shape != y.shape
        or not np.isfinite(scores).all()
        or not ((0 <= scores) & (scores <= 1)).all()
    ):
        raise ValueError("Expected one finite probability per example")
    negative = np.sort(scores[y == 0])
    positive = scores[y == 1]
    left = np.searchsorted(negative, positive, side="left")
    right = np.searchsorted(negative, positive, side="right")
    return {"wins": int(left.sum()), "ties": int((right - left).sum())}


def load_predictions(folder, original):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    base = folder / "fraud-baseline"
    spline = folder / "fraud-spline-20261106"
    lgb = folder / "fraud-tuning-20261106/lightgbm_validation.npy"
    train = ROOT / "data/playground-series-s6e11/train.csv"
    if digest(train) != BASE["data_sha256"]["train.csv"]:
        raise ValueError("Training file differs from the published experiment")
    if original and (
        digest(lgb) != TUNED["prediction_sha256"]
        or digest(base / "split_indices.npz") != BASE["split_sha256"]
    ):
        raise ValueError("Original split or LightGBM probabilities changed")
    frame = pd.read_csv(train, usecols=["id", "is_fraud"])
    fit, val = train_test_split(
        np.arange(len(frame)),
        test_size=0.2,
        stratify=frame.is_fraud,
        random_state=BASE["seed"],
    )
    with np.load(base / "split_indices.npz") as split:
        np.testing.assert_array_equal(split["validation"], val)
        np.testing.assert_array_equal(split["fit"], fit)
    y = frame.is_fraud.to_numpy()[val]

    def predictions(path):
        saved = pd.read_csv(path / "validation_predictions.csv")
        np.testing.assert_array_equal(saved.id, frame.id.iloc[val])
        np.testing.assert_array_equal(saved.is_fraud, y)
        return saved

    baseline = predictions(base)
    models = {
        "Logistic regression": baseline.logistic_probability.to_numpy(),
        "CatBoost": baseline.catboost_probability.to_numpy(),
        "Spline logistic regression": predictions(spline).probability.to_numpy(),
        "LightGBM": np.load(lgb, allow_pickle=False),
    }
    return y, models


def calculate(folder, original):
    from sklearn.metrics import roc_auc_score

    y, models = load_predictions(folder, original)
    counts = {"positives": int(sum(y)), "negatives": int(len(y) - sum(y)), "models": {}}
    for name, scores in models.items():
        pairs = count_pairs(y, scores)
        check(auc(pairs, counts), roc_auc_score(y, scores))
        counts["models"][name] = pairs
    return counts


def auc(pairs, counts):
    total = counts["positives"] * counts["negatives"]
    wins, ties = pairs["wins"], pairs["ties"]
    if min(wins, ties) < 0 or wins + ties > total or total <= 0:
        raise ValueError("Invalid positive-negative pair counts")
    return Fraction(2 * wins + ties, 2 * total)


def check(value, expected):
    if abs(float(value) - expected) > 1e-12 or not math.isfinite(expected):
        raise ValueError(f"AUC mismatch: {value} vs {expected}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-artifacts", type=Path, help="Directory with all three run folders"
    )
    parser.add_argument(
        "--original",
        action="store_true",
        help="Require the original private file hashes",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print only the aggregate counts"
    )
    args = parser.parse_args()
    if args.original and not args.from_artifacts:
        parser.error("--original requires --from-artifacts")
    counts = (
        calculate(args.from_artifacts, args.original)
        if args.from_artifacts
        else read("pair-counts.json")
    )
    if counts["positives"] != BASE["positive_counts"]["validation"] or (
        counts["positives"] + counts["negatives"] != BASE["split_sizes"]["validation"]
    ):
        raise ValueError("Wrong validation population")
    for name, recorded in RECORDED.items():
        value = auc(counts["models"][name], counts)
        if args.original or not args.from_artifacts:
            check(value, recorded)
        if not args.json:
            print(f"{name}   local ROC-AUC {value}   archived sklearn {recorded}")
    if args.json:
        print(json.dumps(counts, indent=2))
    else:
        k = read("2026-12-22-final.json")["kaggle"]
        print(
            f"Kaggle leaderboard (model unknown)   public {k['public']['score']}   final {k['final']['score']}"
        )


if __name__ == "__main__":
    main()
