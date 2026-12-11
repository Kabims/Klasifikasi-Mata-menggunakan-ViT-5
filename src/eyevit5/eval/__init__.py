"""Evaluation metrics, threshold tuning, and literature comparison."""

from eyevit5.eval.metrics import compute_all_metrics, compute_macro_auc, compute_ovr_kappa
from eyevit5.eval.thresholds import tune_thresholds, apply_thresholds
from eyevit5.eval.compare import generate_comparison_table

__all__ = [
    "compute_all_metrics",
    "compute_macro_auc",
    "compute_ovr_kappa",
    "tune_thresholds",
    "apply_thresholds",
    "generate_comparison_table",
]
