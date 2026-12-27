"""Compare tuned fraud models using the frozen baseline split."""

import hashlib
import importlib.metadata
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

BASE = Path("artifacts/reproduction/fraud-baseline")
OUT = Path("artifacts/reproduction/fraud-tuning-20261106")
DATA = Path("data/playground-series-s6e11")
SEED = 20261106


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def features(frame, engineered):
    x = frame.drop(columns=["id", "is_fraud"], errors="ignore").copy()
    if engineered:
        x["amount_to_balance"] = x.amount_usd / (1.0 + x.account_balance_usd)
        x["amount_times_txn_count"] = x.amount_usd * x.txn_count_last_24h
        x["txn_count_per_elapsed_hour"] = x.txn_count_last_24h / (
            1.0 + x.hours_since_last_txn
        )
        x["distance_per_elapsed_hour"] = x.distance_from_home_km / (
            1.0 + x.hours_since_last_txn
        )
        x["velocity_times_merchant_risk"] = x.velocity_score * x.merchant_risk_score
        x["hour_sin"] = np.sin(2 * np.pi * x.time_of_day_hour / 24)
        x["hour_cos"] = np.cos(2 * np.pi * x.time_of_day_hour / 24)
        x["week_sin"] = np.sin(2 * np.pi * x.day_of_week / 7)
        x["week_cos"] = np.cos(2 * np.pi * x.day_of_week / 7)
        flags = [
            "is_foreign_transaction",
            "is_new_merchant",
            "used_vpn",
            "ip_country_mismatch",
            "billing_shipping_mismatch",
            "is_ai_generated_scam_attempt",
        ]
        x["risk_flag_count"] = x[flags].astype(int).sum(axis=1)
        for a, b in [
            ("channel", "auth_method"),
            ("channel", "device_type"),
            ("merchant_category", "channel"),
        ]:
            x[a + "__" + b] = x[a].astype(str) + "|" + x[b].astype(str)
    return x


def lgb_frame(x, train_idx):
    x = x.copy()
    mappings = {}
    for c in x.select_dtypes(include=["object", "str", "string"]).columns:
        categories = sorted(x.iloc[train_idx][c].astype(str).unique().tolist())
        mappings[c] = categories
        x[c] = pd.Categorical(x[c].astype(str), categories=categories)
    return x, mappings


def cat_frame(x):
    x = x.copy()
    columns = x.select_dtypes(
        include=["object", "str", "string", "bool"]
    ).columns.tolist()
    x[columns] = x[columns].astype(str)
    return x, columns


def main():
    time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((BASE / "metrics.json").read_text())
    for name, h in baseline["data_sha256"].items():
        assert digest(DATA / name) == h, "Input changed: " + name
    assert digest(BASE / "split_indices.npz") == baseline["split_sha256"]
    split = np.load(BASE / "split_indices.npz")
    inner, stop, fit, val = [
        split[k] for k in ["inner_train", "early_stopping", "fit", "validation"]
    ]
    assert set(fit).isdisjoint(val) and set(inner).isdisjoint(stop)
    data = pd.read_csv(DATA / "train.csv")
    y = data.is_fraud.astype(int)
    baseline_predictions = pd.read_csv(BASE / "validation_predictions.csv")
    assert np.array_equal(
        data.id.iloc[val].to_numpy(), baseline_predictions.id.to_numpy()
    )
    assert np.array_equal(
        y.iloc[val].to_numpy(), baseline_predictions.is_fraud.to_numpy()
    )
    original_auc = roc_auc_score(y.iloc[val], baseline_predictions.catboost_probability)
    assert abs(original_auc - baseline["models"]["catboost"]["validation_auc"]) < 1e-12
    report = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "metric": "ROC-AUC",
        "seed": SEED,
        "baseline_validation_auc": float(original_auc),
        "data_sha256": baseline["data_sha256"],
        "split_sha256": baseline["split_sha256"],
        "script_sha256": digest(Path(__file__)),
        "split_sizes": baseline["split_sizes"],
        "positive_counts": baseline["positive_counts"],
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["lightgbm", "catboost", "pandas", "numpy", "scikit-learn"]
        },
        "selection_protocol": "Six LightGBM configurations and one longer CatBoost run selected on inner holdout; blend weights chosen on inner holdout. Only LightGBM compared with baseline on the identical development holdout. This reused holdout is not an independent final test.",
        "trials": [],
        "kaggle_score": None,
    }

    def save():
        (OUT / "metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    save()
    common = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.04,
        "n_estimators": 1500,
        "n_jobs": 6,
        "verbosity": -1,
        "random_state": SEED,
        "deterministic": True,
        "force_col_wise": True,
    }
    configurations = [
        (
            "raw_small",
            False,
            {"num_leaves": 15, "min_child_samples": 150, "reg_lambda": 5.0},
        ),
        (
            "raw_medium",
            False,
            {"num_leaves": 31, "min_child_samples": 150, "reg_lambda": 5.0},
        ),
        (
            "raw_large",
            False,
            {"num_leaves": 63, "min_child_samples": 100, "reg_lambda": 10.0},
        ),
        (
            "features_small",
            True,
            {"num_leaves": 15, "min_child_samples": 150, "reg_lambda": 5.0},
        ),
        (
            "features_medium",
            True,
            {"num_leaves": 31, "min_child_samples": 150, "reg_lambda": 5.0},
        ),
        (
            "features_regularized",
            True,
            {
                "num_leaves": 31,
                "min_child_samples": 400,
                "reg_lambda": 20.0,
                "colsample_bytree": 0.85,
                "subsample": 0.85,
                "subsample_freq": 1,
            },
        ),
    ]
    best = None
    for name, engineered, params in configurations:
        print("Training", name, flush=True)
        t = time.perf_counter()
        x, _mappings = lgb_frame(features(data, engineered), inner)
        model = lgb.LGBMClassifier(**common, **params)
        model.fit(
            x.iloc[inner],
            y.iloc[inner],
            eval_set=[(x.iloc[stop], y.iloc[stop])],
            eval_metric="auc",
            callbacks=[
                lgb.early_stopping(100, first_metric_only=True, verbose=False),
                lgb.log_evaluation(250),
            ],
        )
        # Explicitly select AUC, not binary log loss, for early stopping below via metric='auc'.
        pred = model.predict_proba(x.iloc[stop])[:, 1]
        score = float(roc_auc_score(y.iloc[stop], pred))
        trial = {
            "name": name,
            "engineered": engineered,
            "parameters": {**common, **params},
            "best_iteration": model.best_iteration_,
            "inner_auc": score,
            "seconds": time.perf_counter() - t,
        }
        report["trials"].append(trial)
        save()
        model.booster_.save_model(str(OUT / (name + ".txt")))
        np.save(OUT / (name + "_inner.npy"), pred)
        print(
            "Completed",
            name,
            "inner AUC",
            score,
            "iterations",
            model.best_iteration_,
            flush=True,
        )
        if best is None or score > best["inner_auc"]:
            best = trial
            best_pred = pred
    report["selected_lightgbm"] = best["name"]
    save()
    print("Training longer CatBoost with engineered features", flush=True)
    t = time.perf_counter()
    cx, cat_cols = cat_frame(features(data, True))
    cat_params = {
        "iterations": 1000,
        "depth": 6,
        "learning_rate": 0.05,
        "l2_leaf_reg": 8,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": SEED,
        "thread_count": 6,
        "allow_writing_files": False,
    }
    cat = CatBoostClassifier(**cat_params)
    cat.fit(
        cx.iloc[inner],
        y.iloc[inner],
        cat_features=cat_cols,
        eval_set=(cx.iloc[stop], y.iloc[stop]),
        early_stopping_rounds=120,
        verbose=100,
    )
    cat_pred = cat.predict_proba(cx.iloc[stop])[:, 1]
    report["catboost"] = {
        "parameters": cat_params,
        "best_iteration_count": cat.best_iteration_ + 1,
        "inner_auc": float(roc_auc_score(y.iloc[stop], cat_pred)),
        "seconds": time.perf_counter() - t,
    }
    cat.save_model(str(OUT / "catboost_inner.cbm"))
    np.save(OUT / "catboost_inner.npy", cat_pred)
    blend_scores = [
        {
            "lightgbm_weight": w,
            "inner_auc": float(
                roc_auc_score(y.iloc[stop], w * best_pred + (1 - w) * cat_pred)
            ),
        }
        for w in [0.0, 0.25, 0.5, 0.75, 1.0]
    ]
    chosen = max(blend_scores, key=lambda b: b["inner_auc"])
    weight = chosen["lightgbm_weight"]
    report["blend_candidates"] = blend_scores
    report["selected_lightgbm_weight"] = weight
    save()
    print("Inner selection:", chosen, flush=True)
    print("Refitting selected recipe for fixed validation comparison", flush=True)
    del cx, cat, model, x
    lx, _mappings = lgb_frame(features(data, best["engineered"]), fit)
    lgb_params = {
        **best["parameters"],
        "n_estimators": best["best_iteration"],
        "n_jobs": 2,
    }
    lm = lgb.LGBMClassifier(**lgb_params)
    lm.fit(lx.iloc[fit], y.iloc[fit])
    lp = lm.predict_proba(lx.iloc[val])[:, 1]

    np.save(OUT / "lightgbm_validation.npy", lp)
    score = float(roc_auc_score(y.iloc[val], lp))
    report["lightgbm_validation_auc"] = score
    report["prediction_sha256"] = digest(OUT / "lightgbm_validation.npy")
    report["blend_scope"] = "Inner validation only"
    save()
    print("LightGBM validation ROC-AUC", score)


if __name__ == "__main__":
    main()
