"""Section 3 follow-up using aligned saved predictions only. No fitting or threshold selection."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score

from results import BASE, load_predictions


def weighted_auc(y, score):
    # Sort once. Bootstrap multiplicities weight tied score groups in each replicate.
    order = np.argsort(score)
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    binary = y[order].astype(np.int64)

    def compute(weights):
        w = weights[order]
        pos = np.add.reduceat(w * binary, starts)
        neg = np.add.reduceat(w * (1 - binary), starts)
        twice_wins = (pos * (2 * np.cumsum(neg) - neg)).sum()
        return float(twice_wins / (2 * pos.sum() * neg.sum()))

    return compute


def diagnostics(y, models, capacity, repeats):
    if not 0 < capacity <= len(y) or repeats < 1:
        raise ValueError("Use a valid transaction count and at least one replicate")
    summary = {"review_capacity": capacity, "replicates": repeats, "seed": BASE["seed"]}
    functions = []
    for name in ("LightGBM", "CatBoost"):
        p = models[name]
        compute = weighted_auc(y, p)
        np.testing.assert_allclose(
            compute(np.ones(len(y), dtype=int)), roc_auc_score(y, p)
        )
        functions.append(compute)
        selected = np.argsort(-p, kind="stable")[:capacity]
        rate, probability = calibration_curve(y, p, n_bins=10, strategy="quantile")
        summary[name] = {
            "frauds_in_review": int(y[selected].sum()),
            "total_frauds": int(y.sum()),
            "average_precision": float(average_precision_score(y, p)),
            "mean_prediction": probability.tolist(),
            "observed_rate": rate.tolist(),
        }
    rng = np.random.default_rng(BASE["seed"])
    classes = [np.flatnonzero(y == c) for c in (0, 1)]
    changes = []
    for _ in range(repeats):
        ids = np.concatenate([rng.choice(group, len(group)) for group in classes])
        weights = np.bincount(ids, minlength=len(y))
        changes.append(functions[0](weights) - functions[1](weights))
    summary["lightgbm_minus_catboost_auc_paired_95"] = np.percentile(
        changes, [2.5, 97.5]
    ).tolist()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-artifacts", type=Path, required=True)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=1000)
    args = parser.parse_args()
    y, models = load_predictions(args.from_artifacts, args.original)
    print(json.dumps(diagnostics(y, models, args.capacity, args.repeats), indent=2))
