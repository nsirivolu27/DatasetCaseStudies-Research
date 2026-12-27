"""Illustration of equations 3–6 on synthetic DICOM slices. No fitting or checkpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from src import config
from src.dataset import ExamDataset
from src.fixture import create_synthetic_dataset
from src.preprocessing import PreprocessConfig
from torch import nn
from torch.nn import functional as F


class ExamCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(4 * (16 + 1), len(config.TARGET_LABELS))

    def forward(self, images, present):
        batch, slots, slices, height, width = images.shape
        if (
            slots != 4
            or present.shape != (batch, slots)
            or not present.any(dim=1).all()
        ):
            raise ValueError(
                "Every exam needs a four-slot mask with at least one readable slot"
            )
        features = self.encoder(images.reshape(-1, 1, height, width))
        pooled = features.reshape(batch, slots, slices, -1).amax(dim=2)
        pooled = pooled.masked_fill(~present.unsqueeze(-1), 0)
        return self.head(torch.cat([pooled.flatten(1), present.float()], dim=1))


def objective(logits, targets, agreement, positive_weight, floor):
    if not 0 < floor <= 1 or targets.shape != logits.shape:
        raise ValueError("Invalid trust floor or target shape")
    if agreement.shape != (logits.size(1),) or positive_weight.shape != agreement.shape:
        raise ValueError("Supply one agreement and positive weight per finding")
    valid = ~targets.isnan()
    if not valid.any():
        return None
    q = targets.masked_fill(~valid, 0)
    if (
        not ((q >= 0) & (q <= 1)).all()
        or not ((agreement >= 0) & (agreement <= 1)).all()
    ):
        raise ValueError("Targets and measured agreement must be in [0,1]")
    trust = (2 * (q - 0.5).abs() * (2 * agreement - 1).clamp_min(0)).clamp(floor, 1)
    weights = trust * valid
    losses = F.binary_cross_entropy_with_logits(
        logits, q, pos_weight=positive_weight, reduction="none"
    )
    return (weights * losses).sum() / weights.sum()


def demo():
    torch.manual_seed(42)
    with TemporaryDirectory() as folder:
        root = create_synthetic_dataset(Path(folder))
        labels = pd.read_csv(root / "train.csv")
        dataset = ExamDataset(
            labels[config.EXAM_ID_COLUMN].tolist(),
            series_csv=root / "train_series.csv",
            series_root=root / "train_series",
            labels=labels,
            preprocess_config=PreprocessConfig(image_size=(16, 16), num_slices=3),
        )
        item = dataset[0]
    images = torch.as_tensor(item["images"]).unsqueeze(0)
    mask = torch.as_tensor(item["presence_mask"]).unsqueeze(0)
    model = ExamCNN()
    logits = model(images, mask)
    torch.testing.assert_close(
        logits, model(images.masked_fill(~mask[:, :, None, None, None], 1), mask)
    )
    # Synthetic targets and agreement values exercise the gradient, never used as evidence.
    q = torch.linspace(0, 1, logits.size(1)).unsqueeze(0)
    q[0, 0] = torch.nan
    agreement = torch.linspace(0.4, 1, logits.size(1))
    alpha = torch.ones_like(agreement)
    loss = objective(logits, q, agreement, alpha, 0.05)
    logits.retain_grad()
    loss.backward()
    weights = (
        (2 * (q - 0.5).abs() * (2 * agreement - 1).clamp_min(0))
        .clamp(0.05, 1)
        .nan_to_num()
    )
    expected = weights * (logits.sigmoid() - q.nan_to_num()) / weights.sum()
    torch.testing.assert_close(logits.grad, expected)
    assert (
        objective(logits, torch.full_like(q, torch.nan), agreement, alpha, 0.05) is None
    )
    print(
        "Synthetic exam passed: 12 logits, missing-slot invariance, masked gradient and empty batch."
    )


if __name__ == "__main__":
    demo()
