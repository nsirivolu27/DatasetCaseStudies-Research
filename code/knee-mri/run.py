"""Check archived counts or audit local knee MRI files without printing private records."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

AUDIT = Path(__file__).resolve().parents[2] / "results/knee-mri/audit.json"


def validate(report):
    n = report["exams"]
    if sum(report[k] for k in ("fully_labeled", "unlabeled", "partial")) != n:
        raise ValueError("Label partitions do not cover the exams")
    if len(report["positives"]) != 12 or any(
        not 0 <= v <= report["fully_labeled"] for v in report["positives"].values()
    ):
        raise ValueError("Invalid per-finding counts")
    for key in ("languages", "vendors"):
        if key in report and sum(report[key].values()) != n:
            raise ValueError(f"Inconsistent {key} counts")
    if any(not 0 <= count <= n for count in report["slot_counts"].values()):
        raise ValueError("Invalid slot availability")
    if "fold_sizes" in report and (
        sum(report["fold_sizes"]) != n - report["fully_labeled"]
        or report["groups_crossing_folds"]
    ):
        raise ValueError("Fold integrity check failed")
    labeled = report["fully_labeled"]
    if labeled:
        report["always_negative_MCL_correct_over_expert_exams"] = (
            f"{labeled - report['positives']['MCL']}/{labeled}"
        )
    return report


def audit(root, metadata=False, scores=None, min_group_size=10):
    import pandas as pd
    from src import config
    from src.labels import load_labels
    from src.series_selection import slot_coverage

    config.set_data_root(root)
    labels = load_labels()
    full = labels.observed.all(axis=1)
    empty = ~labels.observed.any(axis=1)
    experts = labels.values[full]
    series = pd.read_csv(config.TRAIN_SERIES_CSV)
    coverage = slot_coverage(series, labels.values.index).set_index("slot")
    reports = pd.read_csv(config.TRAIN_CSV, usecols=[config.REPORT_COLUMN])
    matches = reports[config.REPORT_COLUMN].fillna("").str.count(r"intact(?=\d)")
    report = {
        "exams": len(labels.values),
        "series": len(series),
        "fully_labeled": int(full.sum()),
        "unlabeled": int(empty.sum()),
        "partial": int((~(full | empty)).sum()),
        "positives": experts.sum().astype(int).to_dict(),
        "slot_counts": coverage.n_selected.to_dict(),
        "affected_reports": int((matches > 0).sum()),
        "replacements": int(matches.sum()),
    }
    if metadata:
        from langdetect import DetectorFactory
        from src.dicom_io import exam_metadata
        from src.reports import load_reports
        from src.site_proxy import build_site_proxy
        from src.splits import build_grouped_folds

        if not config.TRAIN_SERIES_ROOT.is_dir():
            raise ValueError("Need train_series/ for acquisition groups")
        DetectorFactory.seed = 0
        text = load_reports(detect_languages=True)
        headers = exam_metadata(exams=labels.values.index.tolist())
        report["header_warnings"] = int(headers.warning_code.notna().sum())
        proxy = build_site_proxy(headers, text, min_group_size=min_group_size)
        report["languages"] = text.Language.fillna("unknown").value_counts().to_dict()
        report["vendors"] = proxy.normalized_manufacturer.value_counts().to_dict()
        sizes = proxy.site_proxy_key.value_counts()
        report.update(
            groups=len(sizes), smallest=int(sizes.min()), largest=int(sizes.max())
        )
        if (
            proxy.loc[
                ~proxy[config.EXAM_ID_COLUMN].isin(experts.index), "site_proxy_key"
            ].nunique()
            >= 5
        ):
            folds = build_grouped_folds(proxy, labels).assignments
            eligible = folds.dropna(subset=["fold"])
            if not eligible.index.intersection(experts.index).empty:
                raise ValueError("An expert exam was assigned to training")
            report["fold_sizes"] = eligible.fold.value_counts().sort_index().tolist()
            report["groups_crossing_folds"] = int(
                (eligible.groupby("site_proxy_key").fold.nunique() > 1).sum()
            )
        else:
            report["fold_note"] = "Too few eligible acquisition groups for five folds"
    if scores:
        from src.agreement import evaluate_agreement

        result = evaluate_agreement(experts, pd.read_csv(scores))
        if not len(result.overlap_ids):
            raise ValueError("No expert exams matched")
        cols = [
            "label",
            "n_overlap",
            "auc",
            "auc_ci_lower",
            "auc_ci_upper",
            "signed_positive_rate_difference",
        ]
        report["agreement"] = (
            result.per_label[cols]
            .astype(object)
            .where(result.per_label[cols].notna(), None)
            .to_dict("records")
        )
        report["macro_auc_defined_labels"] = (
            None if pd.isna(result.macro_auc) else result.macro_auc
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path)
    source.add_argument("--demo", action="store_true")
    parser.add_argument("--metadata", action="store_true")
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    if args.scores and not args.data:
        parser.error("--scores requires --data")
    if args.demo:
        from src.fixture import create_synthetic_dataset

        with TemporaryDirectory() as folder:
            report = audit(
                create_synthetic_dataset(Path(folder)), metadata=True, min_group_size=1
            )
        report["source"] = "Synthetic DICOM fixture"
    elif args.data:
        report = audit(args.data, args.metadata, args.scores)
        report["source"] = "Local data"
    elif args.metadata:
        parser.error("--metadata requires --data or --demo")
    else:
        report = json.loads(AUDIT.read_text(encoding="utf-8"))
    print(json.dumps(validate(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
