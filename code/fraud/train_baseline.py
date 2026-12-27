"""Reproducible first fraud baseline. Competition data and outputs remain local."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path("data/playground-series-s6e11")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/reproduction/fraud-baseline")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    seed = 20261106
    train = pd.read_csv(args.data / "train.csv")
    test = pd.read_csv(args.data / "test.csv")
    sample = pd.read_csv(args.data / "sample_submission.csv")
    assert train.id.is_unique and test.id.is_unique
    assert set(train.id).isdisjoint(test.id)
    assert sample.columns.tolist() == ["id", "is_fraud"]
    assert sample.id.equals(test.id)
    assert set(train.is_fraud.unique()) == {0.0, 1.0}
    y = train.is_fraud.astype("int8")
    X = train.drop(columns=["id", "is_fraud"])
    X_test = test.drop(columns="id")
    assert X.columns.equals(X_test.columns)
    assert not X.isna().any().any() and not X_test.isna().any().any()
    assert not X.duplicated().any(), "Revisit split design for duplicate rows"
    cat_cols = X.select_dtypes(
        include=["object", "str", "string", "bool"]
    ).columns.tolist()
    num_cols = [c for c in X if c not in cat_cols]
    X[cat_cols] = X[cat_cols].astype(str)
    X_test[cat_cols] = X_test[cat_cols].astype(str)
    fit_idx, val_idx = train_test_split(
        np.arange(len(train)), test_size=0.2, stratify=y, random_state=seed
    )
    inner_idx, stop_idx = train_test_split(
        fit_idx, test_size=0.1, stratify=y.iloc[fit_idx], random_state=seed
    )
    np.savez_compressed(
        args.output / "split_indices.npz",
        fit=fit_idx,
        validation=val_idx,
        inner_train=inner_idx,
        early_stopping=stop_idx,
    )
    result = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "competition": "playground-series-s6e11",
        "metric": "ROC-AUC",
        "data_sha256": {
            n: sha256(args.data / n)
            for n in ["train.csv", "test.csv", "sample_submission.csv"]
        },
        "script_sha256": sha256(Path(__file__)),
        "split_sha256": sha256(args.output / "split_indices.npz"),
        "python": platform.python_version(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["pandas", "numpy", "scikit-learn", "catboost"]
        },
        "training_rows": len(train),
        "test_rows": len(test),
        "features": len(X.columns),
        "categorical_features": cat_cols,
        "numeric_features": num_cols,
        "positive_counts": {
            name: int(y.iloc[idx].sum())
            for name, idx in [
                ("fit", fit_idx),
                ("validation", val_idx),
                ("inner_train", inner_idx),
                ("early_stopping", stop_idx),
            ]
        },
        "split_sizes": {
            name: len(idx)
            for name, idx in [
                ("fit", fit_idx),
                ("validation", val_idx),
                ("inner_train", inner_idx),
                ("early_stopping", stop_idx),
            ]
        },
        "training_positives": int(y.sum()),
        "validation_note": "Stratified random development holdout; no customer identifiers or full timestamps supplied. Validation used to select between two baselines. No claim of temporal or unseen-customer generalization.",
        "kaggle_score": None,
        "models": {},
    }

    def save():
        (args.output / "metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )

    save()
    print("Fitting logistic regression", flush=True)
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), num_cols),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    logistic = make_pipeline(
        preprocessor,
        LogisticRegression(C=1.0, max_iter=500, solver="lbfgs", random_state=seed),
    )
    t = time.perf_counter()
    logistic.fit(X.iloc[fit_idx], y.iloc[fit_idx])
    lr_pred = logistic.predict_proba(X.iloc[val_idx])[:, 1]
    lr_auc = float(roc_auc_score(y.iloc[val_idx], lr_pred))
    result["models"]["logistic_regression"] = {
        "validation_auc": lr_auc,
        "seconds": time.perf_counter() - t,
        "C": 1.0,
        "max_iter": 500,
        "iterations_used": logistic[-1].n_iter_.tolist(),
        "class_weight": None,
    }
    save()
    print("Logistic regression validation ROC-AUC:", lr_auc, flush=True)
    params = {
        "depth": 6,
        "learning_rate": 0.08,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": seed,
        "thread_count": 6,
        "allow_writing_files": False,
    }
    print("Choosing CatBoost iterations on separate inner holdout", flush=True)
    t = time.perf_counter()
    tuning = CatBoostClassifier(iterations=200, **params)
    tuning.fit(
        X.iloc[inner_idx],
        y.iloc[inner_idx],
        cat_features=cat_cols,
        eval_set=(X.iloc[stop_idx], y.iloc[stop_idx]),
        early_stopping_rounds=80,
        verbose=100,
    )
    selected_iterations = tuning.best_iteration_ + 1
    print(
        "Refitting CatBoost on development training rows; iterations:",
        selected_iterations,
        flush=True,
    )
    cat = CatBoostClassifier(iterations=selected_iterations, **params)
    cat.fit(X.iloc[fit_idx], y.iloc[fit_idx], cat_features=cat_cols, verbose=100)
    cb_pred = cat.predict_proba(X.iloc[val_idx])[:, 1]
    cb_auc = float(roc_auc_score(y.iloc[val_idx], cb_pred))
    result["models"]["catboost"] = {
        "validation_auc": cb_auc,
        "seconds": time.perf_counter() - t,
        "selected_iterations": selected_iterations,
        "iteration_cap": 200,
        "early_stopping_rounds": 80,
        "parameters": params,
    }
    result["auc_difference_catboost_minus_logistic"] = cb_auc - lr_auc
    chosen = "catboost" if cb_auc >= lr_auc else "logistic_regression"
    result["selected_model"] = chosen
    save()
    pd.DataFrame(
        {
            "id": train.id.iloc[val_idx].to_numpy(),
            "is_fraud": y.iloc[val_idx].to_numpy(),
            "logistic_probability": lr_pred,
            "catboost_probability": cb_pred,
        }
    ).to_csv(args.output / "validation_predictions.csv", index=False)
    print("CatBoost validation ROC-AUC:", cb_auc, "Selected:", chosen, flush=True)
    print("Refitting selected model on all training rows", flush=True)
    if chosen == "catboost":
        final_model = CatBoostClassifier(iterations=selected_iterations, **params)
        final_model.fit(X, y, cat_features=cat_cols, verbose=100)
        final_model.save_model(str(args.output / "model.cbm"))
    else:
        final_model = logistic.fit(X, y)
        import joblib

        joblib.dump(final_model, args.output / "model.joblib")
    pred = final_model.predict_proba(X_test)[:, 1]
    assert len(pred) == len(sample) and np.isfinite(pred).all()
    assert ((pred >= 0) & (pred <= 1)).all()
    sample["is_fraud"] = pred
    path = args.output / "submission.csv"
    sample.to_csv(path, index=False)
    checked = pd.read_csv(path)
    assert checked.columns.tolist() == ["id", "is_fraud"]
    assert checked.id.equals(test.id) and checked.id.is_unique
    assert checked.is_fraud.between(0, 1).all() and not checked.isna().any().any()
    result["submission"] = {
        "rows": len(checked),
        "sha256": sha256(path),
        "minimum_probability": float(pred.min()),
        "maximum_probability": float(pred.max()),
    }
    result["total_seconds"] = time.perf_counter() - start
    save()
    print(
        "Finished:",
        json.dumps(
            {
                "model": chosen,
                "validation_auc": result["models"][chosen]["validation_auc"],
                "submission": str(path),
                "rows": len(sample),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
