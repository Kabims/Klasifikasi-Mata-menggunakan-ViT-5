"""Unit tests for train-only resampling and leakage guards."""

import numpy as np
import pandas as pd
import pytest

from eyevit5.constants import LABELS
from eyevit5.data.resample import (
    oversample_minorities,
    rebalance_train,
    undersample_majority,
    verify_no_leakage,
)


def _make_df(n=200, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        lab = {l: 0 for l in LABELS}
        r = rng.rand()
        if r < 0.6:
            lab["N"] = 1
        elif r < 0.9:
            lab["D"] = 1
        else:
            lab["H"] = 1
        rows.append({"image": f"{i}.jpg", "patient_id": i // 2, "eye": "left", **lab})
    return pd.DataFrame(rows)


def test_undersample_reduces_only_majority():
    df = _make_df()
    out = undersample_majority(df, {"N": 0.5}, seed=1)
    assert out["N"].sum() == pytest.approx(df["N"].sum() * 0.5, abs=1)
    assert out["D"].sum() == df["D"].sum()
    assert out["H"].sum() == df["H"].sum()


def test_oversample_multiplies_minority():
    df = _make_df()
    out = oversample_minorities(df, {"H": 4}, seed=1)
    assert out["H"].sum() == df["H"].sum() * 4
    assert out["N"].sum() == df["N"].sum()


def test_rebalance_noop_when_unconfigured():
    df = _make_df()
    assert len(rebalance_train(df)) == len(df)


def test_leakage_detected():
    df = _make_df()
    a, b, c = df.iloc[:100], df.iloc[100:150], df.iloc[150:]
    verify_no_leakage(a, b, c)
    with pytest.raises(AssertionError):
        verify_no_leakage(a, pd.concat([b, a.iloc[:1]]), c)


def test_oversample_h_g_o_4_2_2_multilabel_uses_max():
    """Oversampling H:4, G:2, O:2 uses max applicable factor per row (H+G/H+G+O=4x, G+O=2x, others=1x)."""
    rows = [
        {"image": "n.jpg",   "patient_id": 0, "eye": "left", "N": 1, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"image": "d.jpg",   "patient_id": 1, "eye": "left", "N": 0, "D": 1, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"image": "a.jpg",   "patient_id": 2, "eye": "left", "N": 0, "D": 0, "G": 0, "C": 0, "A": 1, "H": 0, "M": 0, "O": 0},
        {"image": "h.jpg",   "patient_id": 3, "eye": "left", "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 1, "M": 0, "O": 0},
        {"image": "g.jpg",   "patient_id": 4, "eye": "left", "N": 0, "D": 0, "G": 1, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"image": "o.jpg",   "patient_id": 5, "eye": "left", "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 1},
        {"image": "go.jpg",  "patient_id": 6, "eye": "left", "N": 0, "D": 0, "G": 1, "C": 0, "A": 0, "H": 0, "M": 0, "O": 1},
        {"image": "hg.jpg",  "patient_id": 7, "eye": "left", "N": 0, "D": 0, "G": 1, "C": 0, "A": 0, "H": 1, "M": 0, "O": 0},
        {"image": "hgo.jpg", "patient_id": 8, "eye": "left", "N": 0, "D": 0, "G": 1, "C": 0, "A": 0, "H": 1, "M": 0, "O": 1},
    ]
    df = pd.DataFrame(rows)
    out = oversample_minorities(df, {"H": 4, "G": 2, "O": 2}, seed=42)

    counts = out["image"].value_counts().to_dict()
    assert counts["n.jpg"] == 1
    assert counts["d.jpg"] == 1
    assert counts["a.jpg"] == 1
    assert counts["g.jpg"] == 2
    assert counts["o.jpg"] == 2
    assert counts["go.jpg"] == 2
    assert counts["h.jpg"] == 4
    assert counts["hg.jpg"] == 4
    assert counts["hgo.jpg"] == 4
    assert len(out) == 1 + 1 + 1 + 2 * 3 + 4 * 3


def test_odir_dataset_selective_augmentation_h_g_o(tmp_path):
    """When augment_only_classes=['H', 'G', 'O'], aug_tf runs ONLY on rows positive for H, G, or O."""
    import cv2
    import torch
    from eyevit5.data.dataset import ODIRDataset

    proc_dir = tmp_path / "proc"
    proc_dir.mkdir(parents=True)
    rows = [
        {"image": "0_n.jpg",  "patient_id": 0, "eye": "left", "N": 1, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"image": "1_d.jpg",  "patient_id": 1, "eye": "left", "N": 0, "D": 1, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"image": "2_a.jpg",  "patient_id": 2, "eye": "left", "N": 0, "D": 0, "G": 0, "C": 0, "A": 1, "H": 0, "M": 0, "O": 0},
        {"image": "3_h.jpg",  "patient_id": 3, "eye": "left", "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 1, "M": 0, "O": 0},
        {"image": "4_g.jpg",  "patient_id": 4, "eye": "left", "N": 0, "D": 0, "G": 1, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"image": "5_o.jpg",  "patient_id": 5, "eye": "left", "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 1},
        {"image": "6_go.jpg", "patient_id": 6, "eye": "left", "N": 0, "D": 0, "G": 1, "C": 0, "A": 0, "H": 0, "M": 0, "O": 1},
        {"image": "7_dh.jpg", "patient_id": 7, "eye": "left", "N": 0, "D": 1, "G": 0, "C": 0, "A": 0, "H": 1, "M": 0, "O": 0},
    ]
    for r in rows:
        cv2.imwrite(str(proc_dir / r["image"]), np.full((16, 16, 3), 120, dtype=np.uint8))
    df = pd.DataFrame(rows)

    def _aug_tf(img):
        return torch.ones((3, 16, 16), dtype=torch.float32)

    def _base_tf(img):
        return torch.zeros((3, 16, 16), dtype=torch.float32)

    ds = ODIRDataset(
        df,
        image_dir=proc_dir,
        transform=_aug_tf,
        base_transform=_base_tf,
        augment_only_classes=["H", "G", "O"],
        return_meta=True,
    )

    used_aug = {}
    for i in range(len(ds)):
        tensor, _, img_name = ds[i]
        used_aug[img_name] = float(tensor[0, 0, 0].item()) == 1.0

    assert used_aug == {
        "0_n.jpg": False,
        "1_d.jpg": False,
        "2_a.jpg": False,
        "3_h.jpg": True,
        "4_g.jpg": True,
        "5_o.jpg": True,
        "6_go.jpg": True,
        "7_dh.jpg": True,
    }


def test_odir_dataset_backward_compatible_without_selective_aug(tmp_path):
    """Without augment_only_classes, transform is applied to every sample as before."""
    import cv2
    import torch
    from eyevit5.data.dataset import ODIRDataset

    proc_dir = tmp_path / "proc"
    proc_dir.mkdir(parents=True)
    rows = [
        {"image": "n.jpg", "patient_id": 0, "eye": "left", "N": 1, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"image": "h.jpg", "patient_id": 1, "eye": "left", "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 1, "M": 0, "O": 0},
    ]
    for r in rows:
        cv2.imwrite(str(proc_dir / r["image"]), np.full((16, 16, 3), 120, dtype=np.uint8))
    df = pd.DataFrame(rows)

    def _aug_tf(img):
        return torch.ones((3, 16, 16), dtype=torch.float32)

    def _base_tf(img):
        return torch.zeros((3, 16, 16), dtype=torch.float32)

    ds = ODIRDataset(df, image_dir=proc_dir, transform=_aug_tf, base_transform=_base_tf)
    for i in range(len(ds)):
        t, _ = ds[i]
        assert float(t[0, 0, 0].item()) == 1.0
