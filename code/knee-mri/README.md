# CNN Processing in Radiology

[Paper](../../papers/rsna-knee-data-audit.pdf) · [Recorded audit counts](../../results/knee-mri/audit.json) · [Tests](tests)

Run from the repository root with Python 3.12 or later. This command uses only the standard library.

```sh
python code/knee-mri/run.py
```

The default run checks the published aggregates against each other and derives the MCL baseline. Of **4,407 exams**, 58 had complete expert labels. Always predicting MCL absent would get **49 of 58** right on that label alone and miss all nine positive exams. The paper reports an audit and a proposed CNN. No trained checkpoint or measured report-label AUC is available.

## Run the pipeline locally

Use a virtual environment. The first demo creates temporary synthetic DICOM files, reads their headers and checks label coverage, report normalization and series availability. It uses a minimum group size of one for the tiny fixture and skips five-fold assignment when there are too few groups.

```sh
python -m pip install -r code/knee-mri/requirements.txt
python code/knee-mri/run.py --demo
python -m pytest code/knee-mri/tests -q
```

For the optional CNN example install PyTorch in the same environment.

```sh
python -m pip install torch
python code/knee-mri/cnn.py
```

This example reads a synthetic exam, runs a shared two-layer slice encoder, pools across slices and passes masked features and slot availability to a 12-output head. It checks the gradient with synthetic soft targets, including an unknown label and an empty batch. It performs no optimizer updates. The architecture and example weights illustrate the equations.

## Audit your own authorized data

Place [RSNA files](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/data) under the ignored `data/knee/` folder. The first command requires `train.csv` and `train_series.csv`. The second also reads `train_series/<study>/<series>/` and estimates languages. The third requires a separate CSV with `StudyInstanceUID` and the [12 finding columns](src/config.py) containing probabilities or blanks.

```sh
python code/knee-mri/run.py --data data/knee
python code/knee-mri/run.py --data data/knee --metadata
python code/knee-mri/run.py --data data/knee --scores data/knee/probabilities.csv
```

Local results depend on the release, available headers and language detection. Compare counts against the archive before interpreting a difference. The metadata run uses a minimum group size of ten. The manual review in Table 2 requires the original reports and expert labels. Text cleanup repairs corrupted decimals and preserves ordinary uses of “intact.”

| Paper section | Implementation |
|---|---|
| 1–2 · Exams, findings and reports | [Index](src/data.py), [labels](src/labels.py), [normalization](src/reports.py) and [audit](run.py) |
| 3 · Imaging and grouped folds | [DICOM](src/dicom_io.py), [slot selection](src/series_selection.py), [preprocessing](src/preprocessing.py), [dataset](src/dataset.py), [acquisition groups](src/site_proxy.py) and [folds](src/splits.py) |
| 4 · CNN and loss | [Equations 3–6](cnn.py), [soft labels](src/soft_labels.py) and [training utilities](src/training.py) |
| 5 · Evaluation | [Agreement](src/agreement.py) reports per-finding ROC-AUC, bootstrap intervals and signed offsets. The macro average covers defined AUCs only. [Inference](src/inference.py) and [submission checks](src/submission.py) accept supplied predictions. |

Keep all scans, reports and row-level results local. The synthetic demo illustrates processing only and has no clinical use.
