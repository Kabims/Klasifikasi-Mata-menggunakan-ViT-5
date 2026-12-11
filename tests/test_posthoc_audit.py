"""Unit tests for post-hoc patient-level aggregation, Normal exclusivity, and bootstrap CI."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from eyevit5.constants import LABELS
from posthoc_audit_metrics import (
    _compute_fast_snapshot,
    _compute_monocular_snapshot,
    aggregate_eye_labels_to_patient,
    aggregate_eye_probs_to_patient,
    apply_normal_exclusivity_rule,
    patient_clustered_bootstrap_ci,
)


def test_aggregate_eye_labels_to_patient_rules():
    """Verify official OIA-ODIR patient-level aggregation from per-eye labels."""
    rows = [
        # Patient 1: both eyes Normal -> patient N=1
        {"split": "train", "patient_id": 1, "eye": "left",  "N": 1, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"split": "train", "patient_id": 1, "eye": "right", "N": 1, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        # Patient 2: one Normal eye + one DR eye -> patient N=0, D=1
        {"split": "train", "patient_id": 2, "eye": "left",  "N": 1, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        {"split": "train", "patient_id": 2, "eye": "right", "N": 0, "D": 1, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0},
        # Patient 3: single remaining valid eye (other eye non-fundus dropped) -> G=1, C=1, N=0
        {"split": "val",   "patient_id": 3, "eye": "right", "N": 0, "D": 0, "G": 1, "C": 1, "A": 0, "H": 0, "M": 0, "O": 0},
    ]
    df_eyes = pd.DataFrame(rows)
    pat = aggregate_eye_labels_to_patient(df_eyes, labels=LABELS).set_index("patient_id")

    assert pat.loc[1, "N"] == 1
    assert int(pat.loc[1, LABELS[1:]].sum()) == 0

    assert pat.loc[2, "N"] == 0
    assert pat.loc[2, "D"] == 1
    assert int(pat.loc[2, ["G", "C", "A", "H", "M", "O"]].sum()) == 0

    assert pat.loc[3, "N"] == 0
    assert pat.loc[3, "G"] == 1
    assert pat.loc[3, "C"] == 1


def test_aggregate_eye_probs_to_patient_modes():
    """Verify domain_consistent (min N / max D..O) vs naive_max_all aggregation."""
    rows = [
        {
            "patient_id": 10,
            "prob_N": 0.90, "prob_D": 0.10, "prob_G": 0.05, "prob_C": 0.02,
            "prob_A": 0.01, "prob_H": 0.01, "prob_M": 0.01, "prob_O": 0.20,
        },
        {
            "patient_id": 10,
            "prob_N": 0.15, "prob_D": 0.85, "prob_G": 0.03, "prob_C": 0.40,
            "prob_A": 0.02, "prob_H": 0.04, "prob_M": 0.03, "prob_O": 0.10,
        },
    ]
    df_eyes = pd.DataFrame(rows)

    dom = aggregate_eye_probs_to_patient(df_eyes, mode="domain_consistent", labels=LABELS)
    assert np.isclose(dom.loc[0, "prob_N"], 0.15)
    assert np.isclose(dom.loc[0, "prob_D"], 0.85)
    assert np.isclose(dom.loc[0, "prob_C"], 0.40)
    assert np.isclose(dom.loc[0, "prob_O"], 0.20)

    naive = aggregate_eye_probs_to_patient(df_eyes, mode="naive_max_all", labels=LABELS)
    assert np.isclose(naive.loc[0, "prob_N"], 0.90)
    assert np.isclose(naive.loc[0, "prob_D"], 0.85)

    with pytest.raises(ValueError):
        aggregate_eye_probs_to_patient(df_eyes, mode="invalid_mode")


def test_apply_normal_exclusivity_rule():
    """Clear Normal when disease is predicted, preserving pure Normal and disease-only rows."""
    y_pred = np.array([
        [1, 1, 0, 0, 0, 0, 0, 0],  # conflict -> N cleared
        [1, 0, 0, 0, 0, 0, 0, 0],  # pure Normal -> preserved
        [0, 0, 1, 1, 0, 0, 0, 0],  # disease-only -> preserved
        [0, 0, 0, 0, 0, 0, 0, 0],  # all-zero -> preserved
    ], dtype=np.int32)
    orig = y_pred.copy()

    cleaned = apply_normal_exclusivity_rule(y_pred, normal_idx=0)
    assert np.array_equal(y_pred, orig), "Input array must not be mutated in place"
    expected = np.array([
        [0, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=np.int32)
    assert np.array_equal(cleaned, expected)


def test_patient_clustered_bootstrap_ci_determinism_and_clustering():
    """Verify determinism with seed=42, valid CI bounds, and whole-patient cluster sampling."""
    # 20 patients x 2 eyes = 40 rows
    pids = np.repeat(np.arange(100, 120), 2)
    rng = np.random.default_rng(7)
    values = rng.uniform(0.0, 1.0, size=len(pids))

    def _metric(idx: np.ndarray) -> dict[str, float]:
        # Since every patient has exactly 2 rows, clustered sampling must yield even counts per pid
        sampled_pids = pids[idx]
        _, counts = np.unique(sampled_pids, return_counts=True)
        assert np.all(counts % 2 == 0)
        return {"mean_val": float(np.mean(values[idx]))}

    ci_a = patient_clustered_bootstrap_ci(pids, _metric, n_boot=100, seed=42)
    ci_b = patient_clustered_bootstrap_ci(pids, _metric, n_boot=100, seed=42)

    assert ci_a["mean_val"]["point"] == pytest.approx(float(np.mean(values)))
    assert ci_a["mean_val"]["ci_low"] <= ci_a["mean_val"]["point"] <= ci_a["mean_val"]["ci_high"]
    assert ci_a["mean_val"] == ci_b["mean_val"]


def test_fast_snapshot_matches_reference_snapshot():
    """Verify fast vectorized bootstrap metrics exactly match compute_all_metrics wrapper."""
    rng = np.random.default_rng(123)
    y_true = rng.integers(0, 2, size=(60, len(LABELS)), dtype=np.int32)
    y_prob = rng.uniform(0.0, 1.0, size=(60, len(LABELS)))
    th = np.linspace(0.2, 0.8, len(LABELS))

    ref = _compute_monocular_snapshot(y_true, y_prob, th, LABELS)
    fast = _compute_fast_snapshot(y_true, y_prob, th, LABELS)
    for key, ref_val in ref.items():
        assert fast[key] == pytest.approx(ref_val, abs=1e-10), f"Mismatch on {key}"

