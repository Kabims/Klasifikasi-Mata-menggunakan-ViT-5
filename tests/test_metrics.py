"""Unit tests for primary, micro F1, diagnostic metrics, and training monitor behavior."""

import csv
import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from eyevit5.eval.metrics import compute_all_metrics
from eyevit5.train.engine import train_model


def test_metrics_consistency_with_sklearn():
    np.random.seed(42)
    y_true = np.random.randint(0, 2, size=(50, 8))
    y_prob = np.random.uniform(0.0, 1.0, size=(50, 8))

    res = compute_all_metrics(y_true, y_prob, thresholds=0.5)

    primary = res["primary"]
    assert "macro_f1" in primary
    assert "micro_f1" in primary
    assert "macro_auc" in primary
    assert "macro_kappa" in primary
    assert res["macro_f1"] == pytest.approx(primary["macro_f1"])
    assert res["micro_f1"] == pytest.approx(primary["micro_f1"])
    assert res["diagnostic"]["micro_f1"] == pytest.approx(primary["micro_f1"])

    # Compare macro F1 and official OIA-ODIR micro F1 (+ 2D multilabel micro F1) against sklearn
    y_pred = (y_prob >= 0.5).astype(int)
    sk_macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    sk_official_micro_f1 = f1_score(y_true.reshape(-1), y_pred.reshape(-1), average="micro", zero_division=0)
    sk_multilabel_micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    assert np.isclose(primary["macro_f1"], sk_macro_f1, atol=1e-5)
    assert np.isclose(primary["micro_f1"], sk_official_micro_f1, atol=1e-5)
    assert np.isclose(primary["micro_f1"], res["oia_odir_official"]["f1_micro_tuned"], atol=1e-5)
    assert np.isclose(res["diagnostic"]["multilabel_micro_f1"], sk_multilabel_micro_f1, atol=1e-5)


def test_single_class_edge_case_no_crash():
    # Synthetic case where one class has 0 positives
    y_true = np.zeros((20, 8), dtype=int)
    y_true[:10, 0] = 1  # only class 0 has positive
    y_prob = np.random.uniform(0.1, 0.9, size=(20, 8))

    # Should not raise exception
    res = compute_all_metrics(y_true, y_prob, thresholds=0.5)
    assert res["primary"]["macro_auc"] >= 0.0
    assert res["primary"]["micro_f1"] >= 0.0


def test_train_model_monitors_macro_f1_and_logs_micro_f1(tmp_path):
    """train_model defaults to monitor='val_macro_f1' and logs val_micro_f1 to CSV and best.pt."""
    torch.manual_seed(42)
    x = torch.randn(8, 4)
    y = torch.tensor(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 0, 0],
            [0, 1, 0],
        ],
        dtype=torch.float32,
    )
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    model = nn.Linear(4, 3)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)

    ckpt_dir = tmp_path / "ckpt"
    csv_path = tmp_path / "training_log.csv"
    result = train_model(
        model=model,
        train_loader=loader,
        val_loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        min_epochs=2,
        max_epochs=2,
        patience=2,
        save_dir=ckpt_dir,
        log_csv_path=csv_path,
        use_amp=False,
    )

    assert len(result["history"]) == 2
    assert "val_macro_f1" in result["history"][0]
    assert "val_micro_f1" in result["history"][0]
    expected_best = max(rec["val_macro_f1"] for rec in result["history"])
    assert result["best_score"] == pytest.approx(expected_best)

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == [
        "epoch",
        "train_loss",
        "val_loss",
        "val_macro_f1",
        "val_micro_f1",
        "val_macro_auc",
        "val_macro_kappa",
        "learning_rate",
    ]
    assert len(rows) == 3

    ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt["monitor"] == "val_macro_f1"
    assert "val_macro_f1" in ckpt
    assert "val_micro_f1" in ckpt
    assert "micro_f1" in ckpt["val_metrics"]["primary"]
