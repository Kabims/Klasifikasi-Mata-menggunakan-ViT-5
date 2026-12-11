"""Unit and integration tests for REC-3 probability calibration and threshold tuning."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eyevit5.constants import LABELS
from eyevit5.eval.metrics import compute_all_metrics, compute_calibration_metrics
from eyevit5.eval.thresholds import (
    _build_bootstrap_weights,
    apply_platt_calibrator,
    apply_thresholds,
    load_calibrator,
    fit_platt_calibrator,
    probs_to_logits,
    tune_thresholds,
)


def test_legacy_tune_thresholds_backward_compatible(tmp_path):
    """Default tune_thresholds preserves legacy strict-'>' ('first') selection & min_precision."""
    # Ties across [0.30, 0.40, 0.50] for class 0 and [0.60, 0.70] for class 1
    y_true = np.zeros((4, len(LABELS)), dtype=np.int32)
    y_true[:2, 0] = 1
    y_true[2:, 1] = 1

    y_prob = np.full((4, len(LABELS)), 0.10, dtype=np.float64)
    y_prob[:2, 0] = [0.55, 0.65]
    y_prob[2:, 0] = [0.15, 0.25]
    y_prob[2:, 1] = [0.75, 0.85]
    y_prob[:2, 1] = [0.40, 0.50]

    out_path = tmp_path / "thresholds.json"
    tuned = tune_thresholds(
        y_val_true=y_true,
        y_val_prob=y_prob,
        grid_start=0.05,
        grid_end=0.95,
        grid_steps=19,  # 0.05 increments: 0.05, 0.10, ..., 0.95
        min_precision=0.15,
        save_path=out_path,
        labels=list(LABELS),
    )

    assert list(tuned.keys()) == list(LABELS)
    # Strict '>' leftmost optimal threshold in 0.05 steps:
    # For class 0: any threshold in (0.25, 0.55] gives F1=1.0 -> leftmost grid step > 0.25 is 0.30
    assert tuned["N"] == pytest.approx(0.30, abs=1e-4)
    # For class 1: any threshold in (0.50, 0.75] gives F1=1.0 -> leftmost grid step > 0.50 is 0.55
    assert tuned["D"] == pytest.approx(0.55, abs=1e-4)
    # Classes without positives fall back cleanly to 0.5
    for zero_lbl in LABELS[2:]:
        assert tuned[zero_lbl] == pytest.approx(0.5, abs=1e-4)

    # Flat JSON structure check
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded == tuned


def test_plateau_median_eliminates_left_bias():
    """tie_breaker='plateau_median' picks median of F1 plateau instead of leftmost edge."""
    y_true = np.array([[1], [1], [0], [0]], dtype=np.int32)
    # Both thresholds [0.30..0.60] yield exact F1 = 1.0
    y_prob = np.array([[0.65], [0.70], [0.25], [0.20]], dtype=np.float64)

    th_first = tune_thresholds(
        y_true, y_prob, grid_start=0.1, grid_end=0.9, grid_steps=9,
        labels=["N"], tie_breaker="first",
    )["N"]
    th_median = tune_thresholds(
        y_true, y_prob, grid_start=0.1, grid_end=0.9, grid_steps=9,
        labels=["N"], tie_breaker="plateau_median", plateau_eps=0.005,
    )["N"]
    th_closest = tune_thresholds(
        y_true, y_prob, grid_start=0.1, grid_end=0.9, grid_steps=9,
        labels=["N"], tie_breaker="plateau_closest_05", plateau_eps=0.005,
    )["N"]

    assert th_first == pytest.approx(0.30, abs=1e-4)
    # Valid F1=1.0 grid points: {0.3, 0.4, 0.5, 0.6} -> median = 0.45
    assert th_median == pytest.approx(0.45, abs=1e-4)
    assert th_closest == pytest.approx(0.50, abs=1e-4)


def test_platt_calibrator_monotonic_auc_invariant_and_reduces_ece(tmp_path):
    """Platt calibration guarantees a_c >= 0.05, preserves per-class AUC, and lowers ECE under pos_weight shift."""
    rng = np.random.default_rng(123)
    n_samples = 600
    n_classes = 3
    labels = ["N", "D", "H"]
    prevalences = [0.40, 0.25, 0.04]  # Imbalanced including rare H (~4%)

    # Simulate true underlying log-odds, then add positive Bayes shift +ln(pos_weight)
    logits = np.zeros((n_samples, n_classes), dtype=np.float64)
    y_true = np.zeros((n_samples, n_classes), dtype=np.int32)
    for c, p in enumerate(prevalences):
        score = rng.normal(0.0, 1.4, size=n_samples)
        bias_true = np.log(p / (1.0 - p))
        prob_true = 1.0 / (1.0 + np.exp(-(score + bias_true)))
        y_true[:, c] = (rng.uniform(0.0, 1.0, size=n_samples) < prob_true).astype(np.int32)
        pos_w = (1.0 - p) / p
        logits[:, c] = (score + bias_true) + np.log(pos_w)

    cal_path = tmp_path / "calibrator.json"
    calibrator = fit_platt_calibrator(y_true, logits, labels=labels, l2=0.01, save_path=cal_path)

    assert calibrator["method"] == "platt"
    assert calibrator["l2"] == pytest.approx(0.01)
    assert set(calibrator["params"].keys()) == set(labels)
    for lbl in labels:
        assert calibrator["params"][lbl]["a"] >= 0.05

    loaded_cal = load_calibrator(cal_path)
    assert loaded_cal == calibrator

    probs_raw = 1.0 / (1.0 + np.exp(-logits))
    probs_cal = apply_platt_calibrator(logits, loaded_cal, labels=labels)
    assert probs_cal.shape == logits.shape
    assert np.all((probs_cal >= 0.0) & (probs_cal <= 1.0))

    # AUC invariance check (strict monotonic increasing transform when a_c >= 0.05)
    for c in range(n_classes):
        auc_raw = roc_auc_score(y_true[:, c], probs_raw[:, c])
        auc_cal = roc_auc_score(y_true[:, c], probs_cal[:, c])
        assert auc_cal == pytest.approx(auc_raw, abs=1e-6)

    # ECE and Brier must drop substantially compared to uncalibrated pos_weight-shifted logits
    cal_raw = compute_calibration_metrics(y_true, probs_raw, n_bins=10, labels=labels)
    cal_after = compute_calibration_metrics(y_true, probs_cal, n_bins=10, labels=labels)
    assert cal_after["macro_ece"] < cal_raw["macro_ece"]
    assert cal_after["macro_brier"] < cal_raw["macro_brier"]

    # Round-trip probs_to_logits check
    re_logits = probs_to_logits(probs_raw)
    assert np.allclose(re_logits, logits, atol=1e-4)


def test_platt_calibrator_handles_degenerate_zero_positive_class():
    """Zero-positive class (e.g. tiny smoke test) safely uses identity Platt params (a=1, b=0)."""
    y_true = np.array([[1, 0], [0, 0], [1, 0], [0, 0]], dtype=np.int32)
    logits = np.array([[1.2, -0.5], [-1.1, 0.3], [0.8, 0.1], [-0.4, -0.8]], dtype=np.float64)
    cal = fit_platt_calibrator(y_true, logits, labels=["N", "H"], l2=0.01)
    assert cal["params"]["H"] == {"a": 1.0, "b": 0.0}
    assert cal["params"]["N"]["a"] >= 0.05
    probs = apply_platt_calibrator(logits, cal, labels=["N", "H"])
    assert not np.any(np.isnan(probs))


def test_patient_level_bootstrap_deterministic_and_grouped():
    """Patient-level bootstrap keeps left/right eye weights identical and is deterministic."""
    patient_ids = np.array([101, 101, 102, 102, 103, 103, 104, 105])
    w1 = _build_bootstrap_weights(len(patient_ids), bootstrap_iters=50, patient_ids=patient_ids, seed=42)
    w2 = _build_bootstrap_weights(len(patient_ids), bootstrap_iters=50, patient_ids=patient_ids, seed=42)
    assert w1.shape == (50, len(patient_ids))
    assert np.array_equal(w1, w2)
    # Eyes of the same patient must always carry identical multiplicity across every resample
    assert np.array_equal(w1[:, 0], w1[:, 1])
    assert np.array_equal(w1[:, 2], w1[:, 3])
    assert np.array_equal(w1[:, 4], w1[:, 5])

    # End-to-end deterministic bootstrap threshold tuning including an all-zero class
    rng = np.random.default_rng(7)
    n_patients = 80
    pids = np.repeat(np.arange(n_patients), 2)
    n_rows = len(pids)
    y_val = np.zeros((n_rows, 3), dtype=np.int32)
    y_val[::3, 0] = 1
    y_val[::5, 1] = 1
    # column 2 intentionally has 0 positives
    probs = np.clip(0.2 + 0.55 * y_val + rng.normal(0.0, 0.15, size=(n_rows, 3)), 0.01, 0.99)

    t1 = tune_thresholds(
        y_val, probs, labels=["N", "D", "H"], min_precision=0.15,
        tie_breaker="plateau_median", plateau_eps=0.005,
        bootstrap_iters=200, bootstrap_agg="logit_mean",
        patient_ids=pids, seed=42,
    )
    t2 = tune_thresholds(
        y_val, probs, labels=["N", "D", "H"], min_precision=0.15,
        tie_breaker="plateau_median", plateau_eps=0.005,
        bootstrap_iters=200, bootstrap_agg="logit_mean",
        patient_ids=pids, seed=42,
    )
    assert t1 == t2
    assert t1["H"] == pytest.approx(0.5, abs=1e-4)
    assert all(0.05 <= v <= 0.95 and not np.isnan(v) for v in t1.values())


def test_calibration_metrics_and_synthetic_rec3_end_to_end():
    """compute_calibration_metrics validates bounds and full synthetic REC-3 workflow passes."""
    # Exact calibration case -> ECE=0, Brier=0
    y_exact = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int32)
    p_exact = y_exact.astype(np.float64)
    m_exact = compute_calibration_metrics(y_exact, p_exact, n_bins=10, labels=["N", "D"])
    assert m_exact["macro_ece"] == pytest.approx(0.0, abs=1e-9)
    assert m_exact["macro_brier"] == pytest.approx(0.0, abs=1e-9)

    # Full synthetic 8-class val -> test REC-3 pipeline
    rng = np.random.default_rng(42)
    n_val_patients, n_test_patients = 200, 200
    val_pids = np.repeat(np.arange(n_val_patients), 2)
    n_val, n_test = len(val_pids), n_test_patients * 2
    prev = [0.38, 0.28, 0.08, 0.08, 0.07, 0.03, 0.06, 0.14]

    def _sim(n_samples: int):
        logits = np.zeros((n_samples, 8), dtype=np.float64)
        y = np.zeros((n_samples, 8), dtype=np.int32)
        for c, p in enumerate(prev):
            s = rng.normal(0.0, 1.3, size=n_samples)
            b = np.log(p / (1.0 - p))
            yt = (rng.uniform(0.0, 1.0, size=n_samples) < (1.0 / (1.0 + np.exp(-(s + b))))).astype(np.int32)
            y[:, c] = yt
            logits[:, c] = (s + b) + np.log((1.0 - p) / p)
        return y, logits

    y_val, z_val = _sim(n_val)
    y_test, z_test = _sim(n_test)

    calibrator = fit_platt_calibrator(y_val, z_val, labels=list(LABELS), l2=0.01)
    p_val_cal = apply_platt_calibrator(z_val, calibrator, labels=list(LABELS))
    thresholds = tune_thresholds(
        y_val_true=y_val,
        y_val_prob=p_val_cal,
        grid_start=0.05,
        grid_end=0.95,
        grid_steps=91,
        min_precision=0.15,
        labels=list(LABELS),
        tie_breaker="plateau_median",
        plateau_eps=0.005,
        bootstrap_iters=200,
        bootstrap_agg="logit_mean",
        patient_ids=val_pids,
        seed=42,
    )

    p_test_raw = 1.0 / (1.0 + np.exp(-z_test))
    p_test_cal = apply_platt_calibrator(z_test, calibrator, labels=list(LABELS))
    th_arr = np.array([thresholds[l] for l in LABELS], dtype=np.float32)

    m_raw = compute_all_metrics(y_test, p_test_raw, thresholds=th_arr, labels=list(LABELS))
    m_cal = compute_all_metrics(y_test, p_test_cal, thresholds=th_arr, labels=list(LABELS))

    assert m_cal["primary"]["macro_auc"] == pytest.approx(m_raw["primary"]["macro_auc"], abs=1e-6)
    assert 0.0 <= m_cal["diagnostic"]["macro_ece"] <= 1.0
    assert 0.0 <= m_cal["diagnostic"]["macro_brier"] <= 1.0
    assert m_cal["diagnostic"]["macro_ece"] < m_raw["diagnostic"]["macro_ece"]
    assert m_cal["diagnostic"]["macro_brier"] < m_raw["diagnostic"]["macro_brier"]
    assert apply_thresholds(p_test_cal, thresholds).shape == y_test.shape
