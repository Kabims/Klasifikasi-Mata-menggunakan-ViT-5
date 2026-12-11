"""Threshold tuning and Platt probability calibration on validation set.

Rules (Proposal §3.4.3, §3.5 & AGENTS.md §7):
- Calibrator and thresholds are fit ONLY on the validation split.
- REC-3 pipeline: per-class L2-regularized Platt calibration on raw logits,
  plateau_median tie-breaking over precision-constrained grid, and
  patient-level bootstrap logit-mean smoothing.
- Legacy behavior preserved by default (tie_breaker="first", bootstrap_iters=0).
- Stored into artifacts/calibrator.json and artifacts/thresholds.json.
- Frozen calibrator and thresholds are evaluated once on the test split.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score

from eyevit5.constants import LABELS

logger = logging.getLogger(__name__)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid on float64 arrays."""
    x_arr = np.asarray(x, dtype=np.float64)
    return np.where(
        x_arr >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(x_arr, 0.0, 500.0))),
        np.exp(np.clip(x_arr, -500.0, 0.0)) / (1.0 + np.exp(np.clip(x_arr, -500.0, 0.0))),
    )


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Safely convert probabilities in [0, 1] back to pre-sigmoid logits."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def fit_platt_calibrator(
    y_true: np.ndarray,
    logits: np.ndarray,
    labels: Optional[list[str]] = None,
    l2: float = 1e-2,
    save_path: Optional[str | Path] = None,
) -> dict:
    """Fit per-class L2-regularized Platt scaling (a_c >= 0.05) on validation logits.

    Minimizes per-class objective:
        BCE(sigma(a_c * z_c + b_c), y_c) + l2 * ((a_c - 1)^2 + 0.1 * b_c^2)
    using scipy.optimize.minimize(..., method="BFGS") with reparameterization
    a_c = 0.05 + exp(u_c) to strictly guarantee a_c >= 0.05 (monotonicity).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    n_samples, n_classes = y_true.shape
    active_labels = labels if labels is not None else list(LABELS)
    params: dict[str, dict[str, float]] = {}

    for c in range(n_classes):
        lbl = active_labels[c] if c < len(active_labels) else f"C{c}"
        yt = y_true[:, c]
        zt = logits[:, c]

        n_pos = float(np.sum(yt))
        if n_samples == 0 or n_pos <= 0.0 or n_pos >= float(n_samples):
            logger.warning(
                "Platt calibration skipped for class %s (n=%d, pos=%.0f); using identity (a=1.0, b=0.0).",
                lbl,
                n_samples,
                n_pos,
            )
            params[lbl] = {"a": 1.0, "b": 0.0}
            continue

        def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            u_clamped = float(np.clip(theta[0], -30.0, 20.0))
            exp_u = float(np.exp(u_clamped))
            a = 0.05 + exp_u
            b = float(theta[1])
            eta = a * zt + b

            # Stable BCE: mean(logaddexp(0, eta) - yt * eta)
            bce = float(np.mean(np.logaddexp(0.0, eta) - yt * eta))
            reg = float(l2 * ((a - 1.0) ** 2 + 0.1 * (b ** 2)))
            loss = bce + reg

            prob = _sigmoid(eta)
            diff = (prob - yt) / float(n_samples)
            grad_a = float(np.dot(diff, zt)) + 2.0 * l2 * (a - 1.0)
            grad_b = float(np.sum(diff)) + 0.2 * l2 * b
            grad_u = grad_a * exp_u if -30.0 < float(theta[0]) < 20.0 else 0.0
            return loss, np.array([grad_u, grad_b], dtype=np.float64)

        x0 = np.array([np.log(0.95), 0.0], dtype=np.float64)  # a_0 = 1.0, b_0 = 0.0
        res = minimize(_loss_and_grad, x0, method="BFGS", jac=True)
        u_opt = float(np.clip(res.x[0], -30.0, 20.0))
        a_opt = max(0.05, 0.05 + float(np.exp(u_opt)))
        b_opt = float(res.x[1])
        params[lbl] = {"a": a_opt, "b": b_opt}
        logger.info("Platt calibrator [%s]: a=%.4f, b=%.4f (success=%s)", lbl, a_opt, b_opt, res.success)

    calibrator = {"method": "platt", "l2": float(l2), "params": params}

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(calibrator, f, indent=2)
        logger.info("Saved Platt calibrator to %s", save_path)

    return calibrator


def apply_platt_calibrator(
    logits: np.ndarray,
    calibrator: dict,
    labels: Optional[list[str]] = None,
) -> np.ndarray:
    """Apply per-class Platt calibration to raw pre-sigmoid logits -> probabilities in [0, 1]."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    n_classes = logits_arr.shape[1]
    active_labels = labels if labels is not None else list(LABELS)
    params = calibrator.get("params", calibrator)

    out_probs = np.empty_like(logits_arr, dtype=np.float64)
    for c in range(n_classes):
        lbl = active_labels[c] if c < len(active_labels) else f"C{c}"
        p_c = params.get(lbl, {"a": 1.0, "b": 0.0})
        a_c = float(p_c.get("a", 1.0))
        b_c = float(p_c.get("b", 0.0))
        out_probs[:, c] = _sigmoid(a_c * logits_arr[:, c] + b_c)

    return out_probs


def load_calibrator(path: str | Path) -> dict:
    """Load saved Platt calibrator parameters from JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def _select_threshold_from_curves(
    f1_row: np.ndarray,
    prec_row: np.ndarray,
    candidates: np.ndarray,
    actual_pos: float,
    default_fallback: float,
    min_precision: float,
    tie_breaker: str,
    plateau_eps: float,
) -> tuple[float, float, str]:
    """Select one optimal threshold from precomputed F1 and precision vectors."""
    if actual_pos <= 0.0:
        return float(default_fallback), 0.0, ", fallback to default (no positives)"

    best_f1 = float(np.max(f1_row))
    if best_f1 <= 0.0:
        return float(default_fallback), 0.0, ", fallback to default (no valid F1)"

    valid_mask = np.ones_like(f1_row, dtype=bool)
    ref_f1 = best_f1
    status_msg = ""

    if min_precision > 0.0:
        prec_mask = prec_row >= min_precision
        if np.any(prec_mask):
            best_f1_with_prec = float(np.max(f1_row[prec_mask]))
            if best_f1_with_prec >= 0.85 * best_f1:
                valid_mask = prec_mask
                ref_f1 = best_f1_with_prec
                status_msg = ", min_prec constraint active"

    if tie_breaker == "first":
        masked_f1 = np.where(valid_mask, f1_row, -1.0)
        idx = int(np.argmax(masked_f1))
        return float(candidates[idx]), float(f1_row[idx]), status_msg

    plateau_mask = valid_mask & (f1_row >= (ref_f1 - plateau_eps - 1e-12))
    plateau_cands = candidates[plateau_mask]
    if len(plateau_cands) == 0:
        masked_f1 = np.where(valid_mask, f1_row, -1.0)
        idx = int(np.argmax(masked_f1))
        return float(candidates[idx]), float(f1_row[idx]), status_msg

    if tie_breaker == "plateau_median":
        return float(np.median(plateau_cands)), float(ref_f1), status_msg
    if tie_breaker == "plateau_closest_05":
        idx_local = int(np.argmin(np.abs(plateau_cands - 0.5)))
        return float(plateau_cands[idx_local]), float(ref_f1), status_msg

    raise ValueError(f"Unsupported tie_breaker '{tie_breaker}'. Expected 'first', 'plateau_median', or 'plateau_closest_05'.")


def _build_bootstrap_weights(
    n_samples: int,
    bootstrap_iters: int,
    patient_ids: Optional[np.ndarray],
    seed: int,
) -> np.ndarray:
    """Build (bootstrap_iters, n_samples) sample-weight matrix W for vectorized resampling."""
    rng = np.random.default_rng(seed)
    if patient_ids is not None:
        pids_arr = np.asarray(patient_ids)
        unique_pids, inv_idx = np.unique(pids_arr, return_inverse=True)
        n_groups = len(unique_pids)
    else:
        n_groups = n_samples
        inv_idx = np.arange(n_samples)

    sampled = rng.integers(0, n_groups, size=(bootstrap_iters, n_groups))
    group_counts = np.zeros((bootstrap_iters, n_groups), dtype=np.float64)
    for b in range(bootstrap_iters):
        group_counts[b] = np.bincount(sampled[b], minlength=n_groups)

    return group_counts[:, inv_idx]


def tune_thresholds(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    grid_start: float = 0.05,
    grid_end: float = 0.95,
    grid_steps: int = 91,
    default_fallback: float = 0.5,
    min_precision: float = 0.0,
    save_path: Optional[str | Path] = None,
    labels: Optional[list[str]] = None,
    tie_breaker: str = "first",
    plateau_eps: float = 0.005,
    bootstrap_iters: int = 0,
    bootstrap_agg: str = "logit_mean",
    patient_ids: Optional[np.ndarray] = None,
    seed: int = 42,
) -> dict[str, float]:
    """Find per-class optimal thresholds maximizing F1-Score on validation set."""
    y_val_true = np.asarray(y_val_true, dtype=np.float64)
    y_val_prob = np.asarray(y_val_prob, dtype=np.float64)
    active_labels = labels if labels is not None else list(LABELS)
    n_samples, n_classes = y_val_true.shape
    candidates = np.linspace(grid_start, grid_end, grid_steps)
    thresholds: dict[str, float] = {}

    if n_samples == 0:
        for c in range(n_classes):
            lbl = active_labels[c] if c < len(active_labels) else f"C{c}"
            thresholds[lbl] = round(float(default_fallback), 4)
        return thresholds

    if bootstrap_iters > 0:
        if patient_ids is not None and len(patient_ids) != n_samples:
            raise ValueError(
                f"patient_ids length ({len(patient_ids)}) does not match y_val_true ({n_samples})."
            )
        weight_matrix = _build_bootstrap_weights(n_samples, bootstrap_iters, patient_ids, seed)
    else:
        weight_matrix = np.ones((1, n_samples), dtype=np.float64)

    for c in range(n_classes):
        lbl = active_labels[c] if c < len(active_labels) else f"C{c}"
        yt = (y_val_true[:, c] > 0.5).astype(np.float64)
        yp = y_val_prob[:, c]

        # Vectorized evaluation across all thresholds and bootstrap resamples:
        # pred_mat: (N, T), weight_matrix: (B, N) -> tp, pred_pos: (B, T)
        pred_mat = (yp[:, None] >= candidates[None, :]).astype(np.float64)
        tp_mat = weight_matrix @ (pred_mat * yt[:, None])
        pred_pos_mat = weight_matrix @ pred_mat
        actual_pos_vec = weight_matrix @ yt

        prec_mat = np.where(pred_pos_mat > 0.0, tp_mat / np.maximum(pred_pos_mat, 1e-12), 0.0)
        denom_f1 = pred_pos_mat + actual_pos_vec[:, None]
        f1_mat = np.where(denom_f1 > 0.0, (2.0 * tp_mat) / np.maximum(denom_f1, 1e-12), 0.0)

        if bootstrap_iters <= 0:
            chosen_th, chosen_f1, status_msg = _select_threshold_from_curves(
                f1_row=f1_mat[0],
                prec_row=prec_mat[0],
                candidates=candidates,
                actual_pos=float(actual_pos_vec[0]),
                default_fallback=default_fallback,
                min_precision=min_precision,
                tie_breaker=tie_breaker,
                plateau_eps=plateau_eps,
            )
        else:
            boot_taus = []
            for b in range(bootstrap_iters):
                if actual_pos_vec[b] <= 0.0:
                    continue
                tau_b, _, _ = _select_threshold_from_curves(
                    f1_row=f1_mat[b],
                    prec_row=prec_mat[b],
                    candidates=candidates,
                    actual_pos=float(actual_pos_vec[b]),
                    default_fallback=default_fallback,
                    min_precision=min_precision,
                    tie_breaker=tie_breaker,
                    plateau_eps=plateau_eps,
                )
                boot_taus.append(tau_b)

            if len(boot_taus) == 0:
                chosen_th = float(default_fallback)
                chosen_f1 = 0.0
                status_msg = ", fallback to default (0 positives across bootstrap)"
            else:
                tau_arr = np.asarray(boot_taus, dtype=np.float64)
                if bootstrap_agg == "logit_mean":
                    tau_clipped = np.clip(tau_arr, 1e-4, 1.0 - 1e-4)
                    mean_logit = float(np.mean(np.log(tau_clipped / (1.0 - tau_clipped))))
                    chosen_th = float(_sigmoid(np.array([mean_logit]))[0])
                elif bootstrap_agg == "median":
                    chosen_th = float(np.median(tau_arr))
                elif bootstrap_agg == "mean":
                    chosen_th = float(np.mean(tau_arr))
                else:
                    raise ValueError(f"Unsupported bootstrap_agg '{bootstrap_agg}'.")

                chosen_f1 = float(f1_score(yt, (yp >= chosen_th).astype(np.int32), zero_division=0))
                status_msg = f", bootstrap B={len(boot_taus)}/{bootstrap_iters} ({bootstrap_agg})"

        thresholds[lbl] = round(chosen_th, 4)
        logger.info(
            "Class %s: optimal threshold = %.4f (Val F1 = %.4f%s)",
            lbl,
            chosen_th,
            chosen_f1,
            status_msg,
        )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(thresholds, f, indent=2)
        logger.info("Saved tuned thresholds to %s", save_path)

    return thresholds


def apply_thresholds(
    y_prob: np.ndarray,
    thresholds: dict[str, float] | list[float] | np.ndarray,
    labels: Optional[list[str]] = None,
) -> np.ndarray:
    """Apply thresholds to probability matrix to get binary predictions."""
    if isinstance(thresholds, dict):
        if labels is not None:
            active_labels = labels
        elif y_prob.shape[1] != len(LABELS):
            active_labels = [lbl for lbl in LABELS if lbl in thresholds]
        else:
            active_labels = list(LABELS)
        th_arr = np.array([thresholds.get(lbl, 0.5) for lbl in active_labels], dtype=np.float32)
    elif isinstance(thresholds, (list, tuple)):
        th_arr = np.asarray(thresholds, dtype=np.float32)
    else:
        th_arr = thresholds

    return (y_prob >= th_arr).astype(np.int32)
