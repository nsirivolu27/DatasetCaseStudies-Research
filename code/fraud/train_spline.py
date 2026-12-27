import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

BASE = Path("artifacts/reproduction/fraud-baseline")
OUT = Path("artifacts/reproduction/fraud-spline-20261106")
DATA = Path("data/playground-series-s6e11")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((BASE / "metrics.json").read_text())
    for n, h in baseline["data_sha256"].items():
        assert sha(DATA / n) == h
    assert sha(BASE / "split_indices.npz") == baseline["split_sha256"]
    d = pd.read_csv(DATA / "train.csv")
    y = d.is_fraud.astype(int)
    x = d.drop(columns=["id", "is_fraud"])
    cont = [
        "amount_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "card_age_months",
        "customer_age",
        "account_balance_usd",
        "velocity_score",
        "merchant_risk_score",
    ]
    categorical = [c for c in x if c not in cont]
    x[categorical] = x[categorical].astype(str)
    s = np.load(BASE / "split_indices.npz")
    inner = s["inner_train"]
    stop = s["early_stopping"]
    fit = s["fit"]
    val = s["validation"]
    result = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Additive spline logistic regression",
        "metric": "ROC-AUC",
        "continuous_features": cont,
        "categorical_features": categorical,
        "split_sha256": baseline["split_sha256"],
        "data_sha256": baseline["data_sha256"],
        "script_sha256": sha(Path(__file__)),
        "trials": [],
        "kaggle_score": None,
    }

    def save():
        (OUT / "metrics.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )

    def build(knots, C):
        prep = ColumnTransformer(
            [
                (
                    "smooth",
                    SplineTransformer(
                        n_knots=knots, degree=3, include_bias=False, sparse_output=True
                    ),
                    cont,
                ),
                ("discrete", OneHotEncoder(handle_unknown="ignore"), categorical),
            ],
            sparse_threshold=1.0,
        )
        return make_pipeline(
            prep,
            StandardScaler(with_mean=False),
            LogisticRegression(C=C, max_iter=400, solver="lbfgs", tol=1e-5),
        )

    best = None
    for knots, C in [(4, 1.0), (8, 1.0), (8, 0.1)]:
        print("Training spline", knots, C, flush=True)
        st = time.perf_counter()
        model = build(knots, C)
        model.fit(x.iloc[inner], y.iloc[inner])
        score = float(
            roc_auc_score(y.iloc[stop], model.predict_proba(x.iloc[stop])[:, 1])
        )
        record = {
            "knots": knots,
            "C": C,
            "inner_auc": score,
            "optimizer_iterations": int(model[-1].n_iter_[0]),
            "seconds": time.perf_counter() - st,
        }
        result["trials"].append(record)
        save()
        print(record, flush=True)
        if best is None or score > best["inner_auc"]:
            best = record
    result["chosen"] = best
    save()
    print("Refitting selected spline on development training rows", flush=True)
    model = build(best["knots"], best["C"])
    model.fit(x.iloc[fit], y.iloc[fit])
    pred = model.predict_proba(x.iloc[val])[:, 1]
    score = float(roc_auc_score(y.iloc[val], pred))
    result["validation_auc"] = score
    result["development_optimizer_iterations"] = int(model[-1].n_iter_[0])
    save()
    pd.DataFrame(
        {
            "id": d.id.iloc[val].to_numpy(),
            "is_fraud": y.iloc[val].to_numpy(),
            "probability": pred,
        }
    ).to_csv(OUT / "validation_predictions.csv", index=False)
    print("Spline validation ROC-AUC:", score, flush=True)
    result["total_seconds"] = time.perf_counter() - started
    result["complete"] = True
    save()


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
