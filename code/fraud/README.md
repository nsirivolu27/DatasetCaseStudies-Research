# Credit Card Fraud Detection

[Paper](../../papers/credit-card-fraud-research.pdf) · [Experiment records](../../results/fraud) · [Leaderboard evidence](../../results/fraud/2026-12-22-final.json)

Run from the repository root. Python 3.12 alone can reproduce the validation score calculation without training or downloading transaction data.

```sh
python code/fraud/results.py
```

## Section 1 · Evaluation

[results.py](results.py) computes the fraction of fraud–nonfraud pairs ranked correctly, counting ties as half a win. The [aggregate counts](../../results/fraud/pair-counts.json) came from saved predictions on the same 139,992 development rows, including 2,338 frauds. The script checks the exact fractions against the recorded scikit-learn scores. The development split was reused for comparisons.

## Section 2 · Completed experiments

| Model | Local validation ROC-AUC | Code | Run record |
|---|---:|---|---|
| Logistic regression | 0.9410061337880624 | [Baseline](train_baseline.py) | [Metrics](../../results/fraud/2026-11-06-baseline.json) |
| CatBoost | 0.9442151782771007 | [Baseline](train_baseline.py) | [Metrics](../../results/fraud/2026-11-06-baseline.json) |
| Spline logistic regression | 0.9435481657852482 | [Spline](train_spline.py) | [Metrics](../../results/fraud/2026-11-06-spline.json) |
| LightGBM | 0.9442992026859772 | [Tuning](train_tuned.py) | [Metrics](../../results/fraud/2026-11-06-tuning-stopped.json) |

**Kaggle** recorded 0.94556 public and 0.94127 final ROC-AUC. The leaderboard identifies the team only. The local baseline produced a CatBoost CSV, but the uploaded file and model remain unverified. Only the inner split was scored for the longer CatBoost and its blend.

## Section 3 · Follow-up analysis

[diagnostics.py](diagnostics.py) implements a [new local analysis](../../results/fraud/diagnostics.json) of the original saved predictions. The paired 95% bootstrap interval for LightGBM minus CatBoost ROC-AUC includes zero. At an illustrative capacity of 1,000 reviews, CatBoost found 711 of 2,338 frauds and LightGBM found 702. These findings describe the same development rows. The bootstrap resamples transactions within each class 1,000 times, preserving model pairs. It cannot measure model selection bias or retraining variability.

The JSON also gives average precision and observed versus predicted rates by score quantile. Review ties follow validation row order. Neural models and nested cross-validation remain proposals in the paper.

## Optional full reproduction

These commands **train models** and can use substantial memory. Use a separate Python 3.12 environment. Place the original [competition files](https://www.kaggle.com/competitions/playground-series-s6e11/data) in `data/playground-series-s6e11/` as `train.csv`, `test.csv` and `sample_submission.csv`. Keep the original row order. Run each command separately, in order.

```sh
python -m pip install -r code/fraud/requirements.txt
python code/fraud/train_baseline.py
python code/fraud/train_spline.py
python code/fraud/train_tuned.py
python code/fraud/results.py --from-artifacts artifacts/reproduction
python code/fraud/diagnostics.py --from-artifacts artifacts/reproduction --capacity 1000
```

The baseline freezes the stratified split with seed 20261106 and writes a local submission CSV under `artifacts/reproduction/fraud-baseline/`. The other scripts reuse the split. Tuning evaluates six LightGBM configurations and a longer CatBoost on the inner split, then evaluates only the selected LightGBM on the outer split. No command uploads anything.

The scripts adapt the original runs to separate output folders. Run records retain the original script hashes. Libraries and hardware can affect fresh fits. Use `--json` with the results command to export aggregate pair counts. The optional `--original` check requires the original private prediction and split files, which are excluded from Git.
