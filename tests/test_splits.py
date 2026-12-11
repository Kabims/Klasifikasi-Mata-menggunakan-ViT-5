"""Unit tests for patient-level multi-label split logic."""

import numpy as np
import pandas as pd
import pytest

from eyevit5.constants import LABELS
from eyevit5.data.split import make_splits


@pytest.fixture
def dummy_labels_df():
    """Create synthetic multi-label dataset with 100 patients (200 eyes)."""
    np.random.seed(42)
    rows = []
    for pid in range(100):
        # Generate some binary labels
        labels = np.random.binomial(1, 0.2, size=len(LABELS))
        # Ensure at least one label is active
        if labels.sum() == 0:
            labels[0] = 1

        for eye in ["left", "right"]:
            img_name = f"{pid}_{eye}.jpg"
            row = {"image": img_name, "patient_id": pid, "eye": eye}
            for c, lbl in enumerate(LABELS):
                row[lbl] = int(labels[c])
            rows.append(row)
    return pd.DataFrame(rows)


def test_split_no_patient_leakage(dummy_labels_df):
    pytest.importorskip("iterstrat")
    split_df = make_splits(dummy_labels_df, seed=42)

    train_pids = set(split_df[split_df["split"] == "train"]["patient_id"])
    val_pids = set(split_df[split_df["split"] == "val"]["patient_id"])
    test_pids = set(split_df[split_df["split"] == "test"]["patient_id"])

    # Strict disjointness
    assert len(train_pids & val_pids) == 0
    assert len(train_pids & test_pids) == 0
    assert len(val_pids & test_pids) == 0

    # Both eyes of each patient in same split
    for pid, grp in split_df.groupby("patient_id"):
        assert grp["split"].nunique() == 1
