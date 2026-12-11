"""Evaluation metrics for multi-label ocular disease classification.

Primary evaluation metrics (Proposal §3.6.1 & Tabel 3.2):
- Macro F1-Score (Equations 3.3-3.4)
- Macro AUC-ROC (Equation 3.4, evaluated on continuous Sigmoid probabilities)
- Macro Cohen's Kappa (Equation 3.5, computed one-vs-rest per class then averaged)

Diagnostic / supplementary metrics:
- Per-class F1, AUC-ROC, Cohen's Kappa, Precision, Recall, Per-label Accuracy
- Exact-match Accuracy (subset accuracy)
- Micro F1, Precision, Recall
"""

import logging
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from eyevit5.constants import LABELS, LABEL_NAMES

logger = logging.getLogger(__name__)


def compute_ovr_kappa(y_true_col: np.ndarray, y_pred_col: np.ndarray) -> float:
    """Compute Cohen's Kappa for a single class (one-vs-rest)."""
    try:
        # If all true or all pred are one class, handle edge case safely
        if len(np.unique(y_true_col)) < 2 and len(np.unique(y_pred_col)) < 2:
            return 1.0 if np.array_equal(y_true_col, y_pred_col) else 0.0
        return float(cohen_kappa_score(y_true_col, y_pred_col))
    except Exception as e:
        logger.warning("Error computing Cohen's Kappa: %s", e)
        return 0.0


def compute_macro_auc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, list[float]]:
    """Compute Macro AUC-ROC and per-class AUC-ROC.

    Skips classes that have no positive or no negative samples.
    """
    n_classes = y_true.shape[1]
    class_aucs = []
    for c in range(n_classes):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        if len(np.unique(yt)) < 2:
            logger.warning("Class %d has only one ground-truth class present, setting AUC=0.5", c)
            class_aucs.append(0.5)
        else:
            try:
                auc_c = float(roc_auc_score(yt, yp))
                class_aucs.append(auc_c)
            except Exception as e:
                logger.warning("AUC computation failed for class %d: %s", c, e)
                class_aucs.append(0.5)
    macro_auc = float(np.mean(class_aucs))
    return macro_auc, class_aucs


def compute_odir_official_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Union[float, list[float], np.ndarray] = 0.5,
) -> dict:
    """Compute official OIA-ODIR benchmark metrics (Script/evaluation.py, Li et al.).

    In the official OIA-ODIR Script/evaluation.py (`ODIR_Metrics`), predictions across
    all 8 classes are flattened into 1D vectors (N * C,) and evaluated using:
      - kappa: cohen_kappa_score(gt, pred_binary)
      - f1_micro: f1_score(gt, pred_binary, average='micro')
      - auc: roc_auc_score(gt, pr_prob)
      - final_score: (kappa + f1_micro + auc) / 3.0

    In addition to strict @0.5 thresholding (exact match with Script/evaluation.py),
    this function also reports binary F1 (`average='binary'`) and the same metrics
    using validation-tuned per-class `thresholds`.
    """
    n_samples, n_classes = y_true.shape
    gt_flat = y_true.reshape(-1).astype(np.int32)
    prob_flat = y_prob.reshape(-1).astype(np.float64)

    if len(np.unique(gt_flat)) < 2:
        auc = 0.5
    else:
        try:
            auc = float(roc_auc_score(gt_flat, prob_flat))
        except Exception as e:
            logger.warning("Official ODIR AUC failed: %s", e)
            auc = 0.5

    def _eval_flat(pred_mat: np.ndarray) -> tuple[float, float, float, float, float]:
        pred_flat = pred_mat.reshape(-1).astype(np.int32)
        kap = compute_ovr_kappa(gt_flat, pred_flat)
        f1_micro = float(f1_score(gt_flat, pred_flat, average="micro", zero_division=0))
        f1_bin = float(f1_score(gt_flat, pred_flat, average="binary", zero_division=0))
        final_micro = (kap + f1_micro + auc) / 3.0
        final_bin = (kap + f1_bin + auc) / 3.0
        return kap, f1_micro, f1_bin, float(final_micro), float(final_bin)

    pred_05 = (y_prob >= 0.5).astype(np.int32)
    kap_05, f1_m_05, f1_b_05, fin_m_05, fin_b_05 = _eval_flat(pred_05)

    if isinstance(thresholds, (int, float)):
        thresh_arr = np.full(n_classes, float(thresholds), dtype=np.float32)
    else:
        thresh_arr = np.asarray(thresholds, dtype=np.float32)
    pred_tuned = (y_prob >= thresh_arr).astype(np.int32)
    kap_t, f1_m_t, f1_b_t, fin_m_t, fin_b_t = _eval_flat(pred_tuned)

    return {
        "auc": auc,
        "kappa_05": kap_05,
        "f1_micro_05": f1_m_05,
        "f1_binary_05": f1_b_05,
        "final_score_05": fin_m_05,
        "final_score_binary_05": fin_b_05,
        "kappa_tuned": kap_t,
        "f1_micro_tuned": f1_m_t,
        "f1_binary_tuned": f1_b_t,
        "final_score_tuned": fin_m_t,
        "final_score_binary_tuned": fin_b_t,
    }


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[Union[float, list[float], np.ndarray]] = 0.5,
    labels: Optional[list[str]] = None,
) -> dict:
    """Compute primary and diagnostic metrics.

    Parameters
    ----------
    y_true : (N, C) ground-truth binary labels {0, 1}
    y_prob : (N, C) predicted probabilities in [0, 1]
    thresholds : float or array-like of shape (C,)

    Returns
    -------
    dict with:
      - 'primary': {'macro_f1', 'micro_f1', 'macro_auc', 'macro_kappa'}
        where 'micro_f1' follows the official OIA-ODIR Script/evaluation.py protocol
        (1D flattened vector average='micro', matching 'oia_odir_official.f1_micro_tuned')
      - 'diagnostic': per-class averages, micro metrics, 'multilabel_micro_f1' (2D positive-only), and calibration metrics
      - 'per_class': DataFrame with per-label metrics
    """
    n_samples, n_classes = y_true.shape
    if isinstance(thresholds, (int, float)):
        thresh_arr = np.full(n_classes, float(thresholds))
    else:
        thresh_arr = np.asarray(thresholds, dtype=np.float32)

    # Thresholding
    y_pred = (y_prob >= thresh_arr).astype(np.int32)

    # Primary metrics
    macro_auc, class_aucs = compute_macro_auc(y_true, y_prob)

    per_class_f1 = []
    per_class_prec = []
    per_class_rec = []
    per_class_acc = []
    per_class_kappa = []

    for c in range(n_classes):
        yt = y_true[:, c]
        yp = y_pred[:, c]

        f1_c = float(f1_score(yt, yp, zero_division=0))
        prec_c = float(precision_score(yt, yp, zero_division=0))
        rec_c = float(recall_score(yt, yp, zero_division=0))
        acc_c = float(accuracy_score(yt, yp))
        kap_c = compute_ovr_kappa(yt, yp)

        per_class_f1.append(f1_c)
        per_class_prec.append(prec_c)
        per_class_rec.append(rec_c)
        per_class_acc.append(acc_c)
        per_class_kappa.append(kap_c)

    macro_f1 = float(np.mean(per_class_f1))
    macro_kappa = float(np.mean(per_class_kappa))
    macro_prec = float(np.mean(per_class_prec))
    macro_rec = float(np.mean(per_class_rec))
    per_label_acc = float(np.mean(per_class_acc))
    exact_match_acc = float(accuracy_score(y_true, y_pred))

    # Official OIA-ODIR Micro F1 (1D flattened vector protocol, matching Script/evaluation.py)
    # and 2D multi-label Micro F1 (positive-only, without TN).
    micro_f1 = float(f1_score(y_true.reshape(-1), y_pred.reshape(-1), average="micro", zero_division=0))
    multilabel_micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    micro_prec = float(precision_score(y_true, y_pred, average="micro", zero_division=0))
    micro_rec = float(recall_score(y_true, y_pred, average="micro", zero_division=0))

    active_labels = labels if labels is not None else list(LABELS)
    per_class_rows = []
    for c in range(n_classes):
        lbl = active_labels[c] if c < len(active_labels) else f"C{c}"
        per_class_rows.append({
            "label": lbl,
            "disease_name": LABEL_NAMES.get(lbl, lbl),
            "threshold": float(thresh_arr[c]),
            "f1_score": per_class_f1[c],
            "auc_roc": class_aucs[c],
            "cohen_kappa": per_class_kappa[c],
            "precision": per_class_prec[c],
            "recall": per_class_rec[c],
            "accuracy": per_class_acc[c],
            "support_pos": int(y_true[:, c].sum()),
            "support_neg": int((1 - y_true[:, c]).sum()),
        })

    per_class_df = pd.DataFrame(per_class_rows)
    oia_official = compute_odir_official_metrics(y_true, y_prob, thresholds=thresh_arr)
    cal_metrics = compute_calibration_metrics(y_true, y_prob, n_bins=10, labels=active_labels)

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "macro_auc": macro_auc,
        "macro_kappa": macro_kappa,
        "primary": {
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "macro_auc": macro_auc,
            "macro_kappa": macro_kappa,
        },
        "diagnostic": {
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "per_label_accuracy": per_label_acc,
            "exact_match_accuracy": exact_match_acc,
            "micro_f1": micro_f1,
            "multilabel_micro_f1": multilabel_micro_f1,
            "micro_precision": micro_prec,
            "micro_recall": micro_rec,
            "macro_ece": cal_metrics["macro_ece"],
            "macro_brier": cal_metrics["macro_brier"],
            "per_class_ece": cal_metrics["per_class_ece"],
        },
        "oia_odir_official": oia_official,
        "per_class": per_class_df,
    }


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    labels: Optional[list[str]] = None,
) -> dict:
    """Compute per-class and macro Expected Calibration Error (ECE) and Brier score."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n_samples, n_classes = y_true.shape
    active_labels = labels if labels is not None else list(LABELS)

    inner_edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    per_class_ece: dict[str, float] = {}
    per_class_brier: dict[str, float] = {}

    for c in range(n_classes):
        lbl = active_labels[c] if c < len(active_labels) else f"C{c}"
        yt = y_true[:, c]
        yp = y_prob[:, c]

        brier_c = float(np.mean((yp - yt) ** 2)) if n_samples > 0 else 0.0
        ece_c = 0.0
        if n_samples > 0:
            bin_idx = np.digitize(yp, inner_edges, right=True)
            for b in range(n_bins):
                mask = bin_idx == b
                count = int(np.sum(mask))
                if count > 0:
                    acc_b = float(np.mean(yt[mask]))
                    conf_b = float(np.mean(yp[mask]))
                    ece_c += (count / float(n_samples)) * abs(acc_b - conf_b)

        per_class_ece[lbl] = float(ece_c)
        per_class_brier[lbl] = float(brier_c)

    macro_ece = float(np.mean(list(per_class_ece.values()))) if per_class_ece else 0.0
    macro_brier = float(np.mean(list(per_class_brier.values()))) if per_class_brier else 0.0
    return {
        "macro_ece": macro_ece,
        "macro_brier": macro_brier,
        "per_class_ece": per_class_ece,
        "per_class_brier": per_class_brier,
    }
