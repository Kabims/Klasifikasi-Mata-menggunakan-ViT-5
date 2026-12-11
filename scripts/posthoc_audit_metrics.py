"""Read-only post-hoc audit and patient-level evaluation script for OIA-ODIR Series V4.

This script performs verification and supplementary statistical analyses without modifying
any frozen checkpoints, splits, thresholds, or raw dataset files:
1. Verifies 100% consistency between monocular per-eye labels and official OIA-ODIR
   patient-level annotations, summarizes diagnostic keyword mappings, computes label
   cardinality / co-occurrence matrices, and scans all raw images for MD5 duplicates.
2. Evaluates patient-level predictions on the 1,000 On-site test patients via monocular
   left/right aggregation (both domain-consistent min(N)/max(D..O) and naive max).
3. Computes validation-selected global threshold, Macro AP, per-class sensitivity and
   specificity, and patient-clustered bootstrap 95% confidence intervals.
4. Analyzes simultaneous "Normal + disease" prediction conflicts and post-processing
   sensitivity on the frozen test predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eyevit5.constants import LABEL_NAMES, LABELS
from eyevit5.data.labels import (
    _OIA_ARTIFACT_PHRASES,
    _find_oia_odir_annotation_files,
)
from eyevit5.eval.metrics import (
    compute_all_metrics,
    compute_macro_auc,
    compute_odir_official_metrics,
    compute_ovr_kappa,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def aggregate_eye_labels_to_patient(
    df_eyes: pd.DataFrame,
    labels: list[str] = LABELS,
) -> pd.DataFrame:
    """Aggregate per-eye binary labels back to patient level using official OIA-ODIR rules.

    For pathology labels (all labels except ``'N'``), a patient is positive if any valid
    eye is positive (``max``). Label ``'N'`` is ``1`` if and only if all pathology labels
    for that patient equal ``0`` (``Special Explanation on OIA-ODIR.pdf``, Rule 1).
    """
    disease_cols = [lbl for lbl in labels if lbl != "N"]
    has_split = "split" in df_eyes.columns
    group_cols = ["split", "patient_id"] if has_split else ["patient_id"]

    grouped = (
        df_eyes.groupby(group_cols, sort=False, as_index=False)[labels]
        .max()
        .copy()
    )
    if "N" in labels:
        has_any_disease = grouped[disease_cols].sum(axis=1) > 0
        grouped["N"] = (~has_any_disease).astype(int)
    for lbl in labels:
        grouped[lbl] = grouped[lbl].astype(int)

    ordered_cols = [*group_cols, *labels]
    return grouped[ordered_cols]


def aggregate_eye_probs_to_patient(
    df_test_eyes: pd.DataFrame,
    mode: str = "domain_consistent",
    labels: list[str] = LABELS,
) -> pd.DataFrame:
    """Aggregate monocular per-eye predicted probabilities per patient.

    Parameters
    ----------
    df_test_eyes : DataFrame containing ``patient_id`` and ``prob_<label>`` columns.
    mode : ``'domain_consistent'`` (min for Normal ``N``, max for diseases ``D..O``)
        or ``'naive_max_all'`` (max across all 8 classes).
    labels : ordered label list.
    """
    if mode not in ("domain_consistent", "naive_max_all"):
        raise ValueError(f"Unsupported aggregation mode: {mode!r}")
    if "patient_id" not in df_test_eyes.columns:
        raise ValueError("df_test_eyes must include a 'patient_id' column.")

    agg_spec: dict[str, str] = {}
    for lbl in labels:
        prob_col = f"prob_{lbl}"
        if prob_col not in df_test_eyes.columns:
            raise ValueError(f"Missing required column: {prob_col}")
        if mode == "domain_consistent" and lbl == "N":
            agg_spec[prob_col] = "min"
        else:
            agg_spec[prob_col] = "max"

    df_pat = df_test_eyes.groupby("patient_id", sort=True, as_index=False).agg(agg_spec)
    return df_pat


def apply_normal_exclusivity_rule(
    y_pred: np.ndarray,
    normal_idx: int = 0,
) -> np.ndarray:
    """Enforce Normal exclusivity by clearing Normal when any disease label is active."""
    out = np.asarray(y_pred, dtype=np.int32).copy()
    if out.ndim != 2 or out.shape[1] <= 1:
        raise ValueError(f"Expected 2D array with >= 2 classes, got shape {out.shape}")
    disease_indices = [idx for idx in range(out.shape[1]) if idx != normal_idx]
    has_disease = out[:, disease_indices].sum(axis=1) > 0
    out[has_disease, normal_idx] = 0
    return out


def patient_clustered_bootstrap_ci(
    patient_ids: np.ndarray,
    metric_fn: Callable[[np.ndarray], dict[str, float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute percentile 95% confidence intervals via patient-clustered bootstrap.

    Resamples unique ``patient_ids`` with replacement, retains all rows belonging to each
    sampled patient (preserving within-patient eye correlation), and returns the point
    estimate alongside 2.5th / 97.5th percentiles for each metric returned by ``metric_fn``.
    """
    pids = np.asarray(patient_ids)
    n_rows = len(pids)
    if n_rows == 0:
        raise ValueError("patient_ids cannot be empty.")

    point = metric_fn(np.arange(n_rows, dtype=np.int64))
    unique_pids = np.unique(pids)
    pid_to_indices = [np.flatnonzero(pids == pid) for pid in unique_pids]
    n_patients = len(unique_pids)

    rng = np.random.default_rng(seed)
    boot_values: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        sampled_cluster_pos = rng.integers(0, n_patients, size=n_patients)
        boot_idx = np.concatenate([pid_to_indices[pos] for pos in sampled_cluster_pos])
        res = metric_fn(boot_idx)
        for k, val in res.items():
            boot_values[k].append(float(val))

    summary: dict[str, dict[str, float]] = {}
    for k, point_val in point.items():
        arr = np.asarray(boot_values[k], dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            ci_low, ci_high = float("nan"), float("nan")
        else:
            ci_low = float(np.percentile(valid, 2.5))
            ci_high = float(np.percentile(valid, 97.5))
        summary[k] = {
            "point": float(point_val),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
        }
    return summary


def _classify_keyword_phrase(phrase: str) -> str:
    """Return the exact OIA-ODIR mapping bucket for a single normalized keyword phrase."""
    if "anterior segment image" in phrase or "no fundus image" in phrase:
        return "Excluded_NonFundus"
    if phrase in ("normal fundus", "normal") or "normal fundus" in phrase:
        return "N"
    if any(art in phrase for art in _OIA_ARTIFACT_PHRASES):
        return "Ignored_Artifact"
    if "retinopathy" in phrase and ("diabetic" in phrase or "proliferative" in phrase):
        return "D"
    if "glaucoma" in phrase:
        return "G"
    if "cataract" in phrase:
        return "C"
    if "age-related macular degeneration" in phrase or "macular degeneration" in phrase:
        return "A"
    if "hypertens" in phrase:
        return "H"
    if "myop" in phrase:
        return "M"
    return "O"


def _read_zip_member(zf: zipfile.ZipFile, suffix: str) -> bytes:
    """Locate and read a unique member ending with ``suffix`` from an archive."""
    matches = [name for name in zf.namelist() if name.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(f"Archive entry ending with {suffix!r} not found.")
    if len(matches) > 1:
        matches.sort(key=len)
    return zf.read(matches[0])


def _extract_predictions_arrays(
    df_pred: pd.DataFrame,
    labels: list[str] = LABELS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (y_true, y_prob, y_pred) matrices from a predictions CSV DataFrame."""
    y_true = df_pred[[f"gt_{lbl}" for lbl in labels]].to_numpy(dtype=np.int32)
    y_prob = df_pred[[f"prob_{lbl}" for lbl in labels]].to_numpy(dtype=np.float64)
    y_pred = df_pred[[f"pred_{lbl}" for lbl in labels]].to_numpy(dtype=np.int32)
    return y_true, y_prob, y_pred


def _tune_global_threshold_on_val(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    grid_start: float = 0.05,
    grid_end: float = 0.98,
    grid_steps: int = 94,
) -> dict[str, float]:
    """Select one scalar threshold across all classes maximizing Val Macro F1."""
    grid = np.round(np.linspace(grid_start, grid_end, grid_steps), 4)
    best_tau = 0.5
    best_f1 = -1.0
    n_classes = y_val_true.shape[1]

    for tau in grid:
        y_pred = (y_val_prob >= tau).astype(np.int32)
        f1s = [f1_score(y_val_true[:, c], y_pred[:, c], zero_division=0) for c in range(n_classes)]
        macro_f1 = float(np.mean(f1s))
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_tau = float(tau)

    return {"global_threshold": best_tau, "val_macro_f1": best_f1}


def _compute_per_class_ap(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, list[float]]:
    """Compute per-class Average Precision (AUPRC) and Macro AP."""
    aps = []
    for c in range(y_true.shape[1]):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        if len(np.unique(yt)) < 2:
            aps.append(float(np.mean(yt)))
        else:
            aps.append(float(average_precision_score(yt, yp)))
    return float(np.mean(aps)), aps


def _compute_sensitivity_specificity(yt: np.ndarray, yp: np.ndarray) -> tuple[int, int, int, int, float, float]:
    """Return TP, TN, FP, FN, sensitivity (TPR), and specificity (TNR)."""
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return tp, tn, fp, fn, float(sens), float(spec)


def _fast_kappa_from_counts(tp: np.ndarray, tn: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    """Compute exact Cohen's kappa from vectorized confusion counts."""
    n = tp + tn + fp + fn
    p_o = np.where(n > 0, (tp + tn) / np.maximum(n, 1), 0.0)
    pos_true = tp + fn
    pos_pred = tp + fp
    neg_true = tn + fp
    neg_pred = tn + fn
    p_e = np.where(n > 0, (pos_true * pos_pred + neg_true * neg_pred) / np.maximum(n * n, 1), 1.0)
    denom = 1.0 - p_e
    same_only = (denom == 0.0) & np.isclose(p_o, 1.0)
    return np.where(same_only, 1.0, np.where(denom > 0, (p_o - p_e) / np.where(denom > 0, denom, 1.0), 0.0))


def _compute_fast_snapshot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: float | np.ndarray,
    labels: list[str] = LABELS,
    include_per_class: bool = False,
) -> dict[str, float]:
    """Fast exact equivalent of ``_compute_monocular_snapshot`` for bootstrap loops."""
    n_samples, n_classes = y_true.shape
    thresh_arr = (
        np.full(n_classes, float(thresholds), dtype=np.float64)
        if isinstance(thresholds, (int, float))
        else np.asarray(thresholds, dtype=np.float64)
    )
    y_pred = (y_prob >= thresh_arr).astype(np.int32)

    tp = np.sum((y_true == 1) & (y_pred == 1), axis=0, dtype=np.float64)
    tn = np.sum((y_true == 0) & (y_pred == 0), axis=0, dtype=np.float64)
    fp = np.sum((y_true == 0) & (y_pred == 1), axis=0, dtype=np.float64)
    fn = np.sum((y_true == 1) & (y_pred == 0), axis=0, dtype=np.float64)

    f1_denom = 2.0 * tp + fp + fn
    f1s = np.where(f1_denom > 0, (2.0 * tp) / np.where(f1_denom > 0, f1_denom, 1.0), 0.0)
    prec_denom = tp + fp
    precs = np.where(prec_denom > 0, tp / np.where(prec_denom > 0, prec_denom, 1.0), 0.0)
    rec_denom = tp + fn
    recs = np.where(rec_denom > 0, tp / np.where(rec_denom > 0, rec_denom, 1.0), 0.0)
    spec_denom = tn + fp
    specs = np.where(spec_denom > 0, tn / np.where(spec_denom > 0, spec_denom, 1.0), 0.0)
    kaps = _fast_kappa_from_counts(tp, tn, fp, fn)
    accs = (tp + tn) / float(n_samples)

    tp_s, tn_s, fp_s, fn_s = float(tp.sum()), float(tn.sum()), float(fp.sum()), float(fn.sum())
    micro_f1_1d = (tp_s + tn_s) / float(n_samples * n_classes)
    ml_denom = 2.0 * tp_s + fp_s + fn_s
    multilabel_micro_f1_2d = (2.0 * tp_s / ml_denom) if ml_denom > 0 else 0.0
    kap_flat = float(_fast_kappa_from_counts(np.array([tp_s]), np.array([tn_s]), np.array([fp_s]), np.array([fn_s]))[0])

    # AUC and AP per class (guard single-class bootstrap samples)
    col_has_both = (y_true.sum(axis=0) > 0) & (y_true.sum(axis=0) < n_samples)
    if np.all(col_has_both):
        class_aucs = roc_auc_score(y_true, y_prob, average=None)
        class_aps = average_precision_score(y_true, y_prob, average=None)
    else:
        class_aucs = np.empty(n_classes, dtype=np.float64)
        class_aps = np.empty(n_classes, dtype=np.float64)
        for c in range(n_classes):
            if col_has_both[c]:
                class_aucs[c] = roc_auc_score(y_true[:, c], y_prob[:, c])
                class_aps[c] = average_precision_score(y_true[:, c], y_prob[:, c])
            else:
                class_aucs[c] = 0.5
                class_aps[c] = float(np.mean(y_true[:, c]))

    yt_flat = y_true.reshape(-1)
    auc_flat = float(roc_auc_score(yt_flat, y_prob.reshape(-1))) if (0 < yt_flat.sum() < len(yt_flat)) else 0.5
    final_score = (kap_flat + micro_f1_1d + auc_flat) / 3.0

    out: dict[str, float] = {
        "macro_f1": float(np.mean(f1s)),
        "macro_auc": float(np.mean(class_aucs)),
        "macro_ap": float(np.mean(class_aps)),
        "macro_kappa": float(np.mean(kaps)),
        "micro_f1_1d": float(micro_f1_1d),
        "multilabel_micro_f1_2d": float(multilabel_micro_f1_2d),
        "exact_match_acc": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "per_label_acc": float(np.mean(accs)),
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "odir_auc_flat": auc_flat,
        "odir_kappa_flat": kap_flat,
        "odir_f1_micro": float(micro_f1_1d),
        "odir_final_score": float(final_score),
    }
    if include_per_class:
        for c, lbl in enumerate(labels):
            out[f"{lbl}_f1"] = float(f1s[c])
            out[f"{lbl}_auc"] = float(class_aucs[c])
            out[f"{lbl}_ap"] = float(class_aps[c])
            out[f"{lbl}_kappa"] = float(kaps[c])
            out[f"{lbl}_sens"] = float(recs[c])
            out[f"{lbl}_spec"] = float(specs[c])
    return out


def _compute_monocular_snapshot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: float | np.ndarray,
    labels: list[str] = LABELS,
) -> dict[str, float]:
    """Compute compact flat dictionary of monocular primary and OIA-ODIR metrics."""
    res = compute_all_metrics(y_true, y_prob, thresholds=thresholds, labels=labels)
    macro_ap, _ = _compute_per_class_ap(y_true, y_prob)
    odir = res["oia_odir_official"]
    use_tuned = not isinstance(thresholds, (int, float))
    return {
        "macro_f1": float(res["primary"]["macro_f1"]),
        "macro_auc": float(res["primary"]["macro_auc"]),
        "macro_ap": float(macro_ap),
        "macro_kappa": float(res["primary"]["macro_kappa"]),
        "micro_f1_1d": float(res["primary"]["micro_f1"]),
        "multilabel_micro_f1_2d": float(res["diagnostic"]["multilabel_micro_f1"]),
        "exact_match_acc": float(res["diagnostic"]["exact_match_accuracy"]),
        "per_label_acc": float(res["diagnostic"]["per_label_accuracy"]),
        "macro_precision": float(res["diagnostic"]["macro_precision"]),
        "macro_recall": float(res["diagnostic"]["macro_recall"]),
        "odir_auc_flat": float(odir["auc"]),
        "odir_kappa_flat": float(odir["kappa_tuned"] if use_tuned else odir["kappa_05"]),
        "odir_f1_micro": float(odir["f1_micro_tuned"] if use_tuned else odir["f1_micro_05"]),
        "odir_final_score": float(odir["final_score_tuned"] if use_tuned else odir["final_score_05"]),
    }


def _scan_raw_image_md5(oia_dir: Path, ann_files: dict[str, Path]) -> dict[str, Any]:
    """Scan all raw .jpg images across official splits for byte-identical MD5 duplicates."""
    split_folder_map = {
        "train": ann_files["train"].parent.parent / "Images",
        "val": ann_files["val"].parent.parent / "Images",
        "test": ann_files["test"].parent.parent / "Images",
    }

    hash_to_records: dict[str, list[dict[str, str]]] = {}
    scanned_counts: dict[str, int] = {}

    for split_name, img_dir in split_folder_map.items():
        files = sorted(img_dir.glob("*.jpg"))
        scanned_counts[split_name] = len(files)
        for p in files:
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            pid = p.stem.split("_")[0]
            hash_to_records.setdefault(digest, []).append(
                {"split": split_name, "image": p.name, "patient_id": pid}
            )

    duplicate_groups = [
        {"md5": md5, "files": recs}
        for md5, recs in hash_to_records.items()
        if len(recs) > 1
    ]
    cross_split_groups = [
        grp for grp in duplicate_groups if len({r["split"] for r in grp["files"]}) > 1
    ]
    cross_patient_groups = [
        grp for grp in duplicate_groups if len({r["patient_id"] for r in grp["files"]}) > 1
    ]

    return {
        "scanned_counts": scanned_counts,
        "total_scanned_images": sum(scanned_counts.values()),
        "unique_md5_count": len(hash_to_records),
        "duplicate_groups": duplicate_groups,
        "n_duplicate_groups": len(duplicate_groups),
        "n_cross_split_duplicate_groups": len(cross_split_groups),
        "n_cross_patient_duplicate_groups": len(cross_patient_groups),
    }


def _audit_official_annotations(
    oia_dir: Path,
    df_split: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Any]:
    """Verify per-eye label consistency vs official Excel files and compute dataset stats."""
    ann_files = _find_oia_odir_annotation_files(oia_dir)
    df_pat_from_eyes = aggregate_eye_labels_to_patient(df_split, labels=LABELS)

    official_frames = []
    phrase_counts: dict[tuple[str, str], int] = {}
    split_match_details = {}

    for split_name in ("train", "val", "test"):
        df_xlsx = pd.read_excel(ann_files[split_name], engine="openpyxl")
        df_off = pd.DataFrame({"split": split_name, "patient_id": df_xlsx["ID"].astype(int)})
        for lbl in LABELS:
            df_off[lbl] = df_xlsx[lbl].astype(int)
        official_frames.append(df_off)

        # Phrase tally across all 2*N eye entries (including skipped non-fundus)
        for kw_col in ("Left-Diagnostic Keywords", "Right-Diagnostic Keywords"):
            for raw_kw in df_xlsx[kw_col]:
                if not isinstance(raw_kw, str) or not raw_kw.strip():
                    key = ("<empty>", "O")
                    phrase_counts[key] = phrase_counts.get(key, 0) + 1
                    continue
                parts = [
                    p.strip()
                    for p in re.split(r"[,，;；]", str(raw_kw).lower().strip())
                    if p.strip()
                ]
                for ph in parts:
                    cat = _classify_keyword_phrase(ph)
                    key = (ph, cat)
                    phrase_counts[key] = phrase_counts.get(key, 0) + 1

        sub_eye = df_pat_from_eyes[df_pat_from_eyes["split"] == split_name]
        merged = df_off.merge(sub_eye, on=["split", "patient_id"], suffixes=("_off", "_eye"), how="left")
        assert len(merged) == len(df_off), f"Patient count mismatch in {split_name}"
        row_matches = np.ones(len(merged), dtype=bool)
        for lbl in LABELS:
            row_matches &= merged[f"{lbl}_off"].to_numpy() == merged[f"{lbl}_eye"].to_numpy()
        split_match_details[split_name] = {
            "patients": int(len(merged)),
            "exact_patient_matches": int(row_matches.sum()),
            "exact_cell_matches": int(
                sum((merged[f"{l}_off"] == merged[f"{l}_eye"]).sum() for l in LABELS)
            ),
            "total_cells": int(len(merged) * len(LABELS)),
            "mismatches": int((~row_matches).sum()),
        }

    df_official_all = pd.concat(official_frames, ignore_index=True)

    # Keyword summary CSV
    kw_rows = [
        {"phrase": ph, "mapped_category": cat, "count": cnt}
        for (ph, cat), cnt in sorted(phrase_counts.items(), key=lambda kv: (-kv[1], kv[0][1], kv[0][0]))
    ]
    df_kw = pd.DataFrame(kw_rows)
    df_kw.to_csv(out_dir / "keyword_mapping_summary.csv", index=False)

    # Co-occurrence matrices
    mat_all = df_split[LABELS].to_numpy(dtype=np.int64)
    coocc_all = pd.DataFrame(mat_all.T @ mat_all, index=LABELS, columns=LABELS)
    coocc_all.to_csv(out_dir / "cooccurrence_matrix_all.csv")

    df_test_split = df_split[df_split["split"] == "test"]
    mat_test = df_test_split[LABELS].to_numpy(dtype=np.int64)
    coocc_test = pd.DataFrame(mat_test.T @ mat_test, index=LABELS, columns=LABELS)
    coocc_test.to_csv(out_dir / "cooccurrence_matrix_test.csv")

    # Cardinality & exclusivity stats
    active_per_eye = mat_all.sum(axis=1)
    k_dist = {str(int(k)): int((active_per_eye == k).sum()) for k in sorted(np.unique(active_per_eye))}
    n_eyes = int(len(df_split))
    n_multilabel = int((active_per_eye >= 2).sum())
    total_positives = int(mat_all.sum())
    n_gt_conflict = int(((df_split["N"] == 1) & (df_split[LABELS[1:]].sum(axis=1) > 0)).sum())

    # Train sqrt weights
    df_train = df_split[df_split["split"] == "train"]
    n_train = len(df_train)
    sqrt_weights = {}
    for lbl in LABELS:
        n_pos = int(df_train[lbl].sum())
        n_neg = int(n_train - n_pos)
        sqrt_weights[lbl] = {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_weight_sqrt": float(np.sqrt(n_neg / n_pos)),
        }

    # MD5 duplicate scan
    md5_info = _scan_raw_image_md5(oia_dir, ann_files)
    with open(out_dir / "duplicate_md5_check.json", "w", encoding="utf-8") as f:
        json.dump(md5_info, f, indent=2)

    total_patients = sum(v["patients"] for v in split_match_details.values())
    total_exact_patients = sum(v["exact_patient_matches"] for v in split_match_details.values())
    total_cells = sum(v["total_cells"] for v in split_match_details.values())
    total_exact_cells = sum(v["exact_cell_matches"] for v in split_match_details.values())

    return {
        "patient_label_consistency": {
            "total_patients": total_patients,
            "exact_patient_matches": total_exact_patients,
            "patient_match_pct": round(100.0 * total_exact_patients / total_patients, 4),
            "total_cells": total_cells,
            "exact_cell_matches": total_exact_cells,
            "per_split": split_match_details,
        },
        "cardinality_and_exclusivity": {
            "valid_eyes": n_eyes,
            "total_positive_labels": total_positives,
            "label_cardinality": round(total_positives / n_eyes, 6),
            "multilabel_eyes_count": n_multilabel,
            "multilabel_eyes_pct": round(100.0 * n_multilabel / n_eyes, 4),
            "active_label_count_distribution": k_dist,
            "gt_normal_with_disease_count": n_gt_conflict,
            "unique_diagnostic_phrases": int(len(df_kw)),
            "total_phrase_occurrences": int(df_kw["count"].sum()),
        },
        "train_sqrt_pos_weights": sqrt_weights,
        "md5_duplicates": {
            "total_scanned_images": md5_info["total_scanned_images"],
            "n_duplicate_groups": md5_info["n_duplicate_groups"],
            "n_cross_split_duplicate_groups": md5_info["n_cross_split_duplicate_groups"],
            "n_cross_patient_duplicate_groups": md5_info["n_cross_patient_duplicate_groups"],
            "duplicate_groups": md5_info["duplicate_groups"],
        },
        "official_onsite_patients": df_official_all[df_official_all["split"] == "test"].reset_index(drop=True),
    }


def _analyze_normal_conflict(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: float | np.ndarray,
    label_name: str,
) -> dict[str, Any]:
    """Measure Normal + disease prediction conflicts and effect of post-processing."""
    thresh_arr = (
        np.full(len(LABELS), float(thresholds), dtype=np.float64)
        if isinstance(thresholds, (int, float))
        else np.asarray(thresholds, dtype=np.float64)
    )
    y_pred_raw = (y_prob >= thresh_arr).astype(np.int32)
    y_pred_post = apply_normal_exclusivity_rule(y_pred_raw, normal_idx=0)

    disease_mask = y_pred_raw[:, 1:].sum(axis=1) > 0
    conflict_mask = (y_pred_raw[:, 0] == 1) & disease_mask
    all_zero_mask = y_pred_raw.sum(axis=1) == 0

    breakdown = {
        lbl: int(((y_pred_raw[:, c] == 1) & conflict_mask).sum())
        for c, lbl in enumerate(LABELS)
        if lbl != "N"
    }

    def _eval_pred(yp: np.ndarray) -> dict[str, float]:
        f1s = [float(f1_score(y_true[:, c], yp[:, c], zero_division=0)) for c in range(len(LABELS))]
        kaps = [float(compute_ovr_kappa(y_true[:, c], yp[:, c])) for c in range(len(LABELS))]
        n_tp, n_tn, n_fp, n_fn, n_sens, n_spec = _compute_sensitivity_specificity(y_true[:, 0], yp[:, 0])
        n_prec = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0.0
        auc_flat = float(roc_auc_score(y_true.reshape(-1), y_prob.reshape(-1)))
        kap_flat = float(compute_ovr_kappa(y_true.reshape(-1), yp.reshape(-1)))
        f1_micro_1d = float(f1_score(y_true.reshape(-1), yp.reshape(-1), average="micro", zero_division=0))
        final_score = (kap_flat + f1_micro_1d + auc_flat) / 3.0
        return {
            "macro_f1": float(np.mean(f1s)),
            "macro_kappa": float(np.mean(kaps)),
            "micro_f1_1d": f1_micro_1d,
            "multilabel_micro_f1_2d": float(f1_score(y_true, yp, average="micro", zero_division=0)),
            "exact_match_acc": float(np.mean(np.all(y_true == yp, axis=1))),
            "odir_kappa_flat": kap_flat,
            "odir_final_score": float(final_score),
            "normal_f1": f1s[0],
            "normal_precision": float(n_prec),
            "normal_recall": n_sens,
            "normal_specificity": n_spec,
            "normal_kappa": kaps[0],
        }

    return {
        "setting": label_name,
        "n_samples": int(len(y_true)),
        "conflict_count": int(conflict_mask.sum()),
        "conflict_pct": round(100.0 * float(conflict_mask.mean()), 4),
        "all_zero_count": int(all_zero_mask.sum()),
        "all_zero_pct": round(100.0 * float(all_zero_mask.mean()), 4),
        "conflict_disease_breakdown": breakdown,
        "metrics_before_postproc": _eval_pred(y_pred_raw),
        "metrics_after_exclusivity": _eval_pred(y_pred_post),
    }


def _write_markdown_report(summary: dict[str, Any], per_class_df: pd.DataFrame, out_path: Path) -> None:
    """Write a concise Markdown report with verified tables for Bab III/IV & Lampiran."""
    cons = summary["dataset_audit"]["patient_label_consistency"]
    card = summary["dataset_audit"]["cardinality_and_exclusivity"]
    mono = summary["monocular_evaluation"]
    pat = summary["patient_level_evaluation"]
    conf_t = summary["normal_exclusivity_analysis"]["tuned"]
    conf_05 = summary["normal_exclusivity_analysis"]["tau_0.5"]

    lines = [
        "# Post-Hoc Audit Report (Frozen OIA-ODIR Series V4 Baseline)",
        "",
        "## 1. Per-Eye vs Official Patient-Level Label Consistency",
        f"- **Exact Patient Matches:** {cons['exact_patient_matches']} / {cons['total_patients']} "
        f"({cons['patient_match_pct']:.2f}%), {cons['exact_cell_matches']} / {cons['total_cells']} cells.",
        f"- **Label Cardinality:** {card['label_cardinality']:.4f} "
        f"({card['total_positive_labels']} positive labels across {card['valid_eyes']} valid eyes).",
        f"- **True Multi-Label Eyes (>= 2 active labels):** {card['multilabel_eyes_count']} / {card['valid_eyes']} "
        f"({card['multilabel_eyes_pct']:.2f}%), distribution `k`: {card['active_label_count_distribution']}.",
        f"- **MD5 Duplicate Scan (10,000 raw JPGs):** {summary['dataset_audit']['md5_duplicates']['n_duplicate_groups']} "
        f"duplicate group(s), cross-split = {summary['dataset_audit']['md5_duplicates']['n_cross_split_duplicate_groups']}.",
        "",
        "## 2. Monocular On-site Evaluation (2,000 Eyes) with 95% Patient-Clustered Bootstrap CI",
        "| Setting | Macro F1 (95% CI) | Macro AUC (95% CI) | Macro AP (95% CI) | Macro Kappa (95% CI) | Final Score OIA-ODIR |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for key, label in [("tuned", "Per-class @tuned (Val)"), ("tau_0.5", "Default @0.5"), ("global_val", f"Global Val (tau={mono['global_val_threshold']:.2f})")]:
        ci = mono["bootstrap_95_ci"][key]
        lines.append(
            f"| {label} | "
            f"{ci['macro_f1']['point']:.4f} [{ci['macro_f1']['ci_low']:.4f}, {ci['macro_f1']['ci_high']:.4f}] | "
            f"{ci['macro_auc']['point']:.4f} [{ci['macro_auc']['ci_low']:.4f}, {ci['macro_auc']['ci_high']:.4f}] | "
            f"{ci['macro_ap']['point']:.4f} [{ci['macro_ap']['ci_low']:.4f}, {ci['macro_ap']['ci_high']:.4f}] | "
            f"{ci['macro_kappa']['point']:.4f} [{ci['macro_kappa']['ci_low']:.4f}, {ci['macro_kappa']['ci_high']:.4f}] | "
            f"{ci['odir_final_score']['point']:.4f} [{ci['odir_final_score']['ci_low']:.4f}, {ci['odir_final_score']['ci_high']:.4f}] |"
        )

    lines.extend([
        "",
        "## 3. Patient-Level Aggregation on 1,000 On-site Patients (No Retraining)",
        "| Aggregation Mode & Threshold | Kappa_flat | F1_micro | AUC_flat | Final Score (95% CI) |",
        "| --- | --- | --- | --- | --- |",
    ])
    for mode_key, mode_lbl in [("domain_consistent", "min(N) + max(D..O)"), ("naive_max_all", "naive max(N..O)")]:
        for th_key, th_lbl in [("tau_0.5", "@0.5"), ("tuned", "@tuned")]:
            m = pat[mode_key]["metrics"][th_key]
            ci = pat[mode_key]["bootstrap_95_ci"][th_key]["odir_final_score"]
            lines.append(
                f"| {mode_lbl} {th_lbl} | {m['odir_kappa_flat']:.4f} | {m['odir_f1_micro']:.4f} | "
                f"{m['odir_auc_flat']:.4f} | {m['odir_final_score']:.4f} [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] |"
            )

    lines.extend([
        "",
        "## 4. Normal + Disease Simultaneous Prediction Conflicts (Monocular On-site)",
        f"- **@tuned:** {conf_t['conflict_count']} / {conf_t['n_samples']} ({conf_t['conflict_pct']:.2f}%) conflicts, "
        f"all-zero = {conf_t['all_zero_count']} ({conf_t['all_zero_pct']:.2f}%). "
        f"Macro F1: {conf_t['metrics_before_postproc']['macro_f1']:.4f} -> {conf_t['metrics_after_exclusivity']['macro_f1']:.4f}; "
        f"Final Score: {conf_t['metrics_before_postproc']['odir_final_score']:.4f} -> {conf_t['metrics_after_exclusivity']['odir_final_score']:.4f}.",
        f"- **@0.5:** {conf_05['conflict_count']} / {conf_05['n_samples']} ({conf_05['conflict_pct']:.2f}%) conflicts, "
        f"all-zero = {conf_05['all_zero_count']} ({conf_05['all_zero_pct']:.2f}%). "
        f"Macro F1: {conf_05['metrics_before_postproc']['macro_f1']:.4f} -> {conf_05['metrics_after_exclusivity']['macro_f1']:.4f}; "
        f"Final Score: {conf_05['metrics_before_postproc']['odir_final_score']:.4f} -> {conf_05['metrics_after_exclusivity']['odir_final_score']:.4f}.",
        "",
        "## 5. Per-Class Test Metrics (@tuned with 95% Bootstrap CI)",
        per_class_df[
            [
                "label",
                "threshold_tuned",
                "f1_tuned",
                "auc_roc",
                "ap",
                "sensitivity_tuned",
                "specificity_tuned",
                "kappa_tuned",
            ]
        ].to_string(index=False),
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_posthoc_audit(
    oia_dir: Path,
    v4_zip: Path,
    out_dir: Path,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the complete read-only post-hoc audit and save outputs to ``out_dir``."""
    if not oia_dir.exists():
        raise FileNotFoundError(f"OIA-ODIR directory not found: {oia_dir}")
    if not v4_zip.exists():
        raise FileNotFoundError(f"V4 result archive not found: {v4_zip}")

    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(v4_zip, "r") as zf:
        df_split = pd.read_csv(io.BytesIO(_read_zip_member(zf, "splits/split_oia_odir_8class.csv")))
        thresholds_dict = json.loads(_read_zip_member(zf, "artifacts/thresholds.json").decode("utf-8"))
        df_val_pred = pd.read_csv(io.BytesIO(_read_zip_member(zf, "results/val_predictions.csv")))
        df_test_pred = pd.read_csv(io.BytesIO(_read_zip_member(zf, "results/test_predictions.csv")))
        test_metrics_exact = json.loads(_read_zip_member(zf, "results/test_metrics.json").decode("utf-8"))

    tuned_thresholds = np.asarray([float(thresholds_dict[lbl]) for lbl in LABELS], dtype=np.float64)

    # 1. Dataset audit
    logger.info("Running dataset & MD5 duplicate audit on %s...", oia_dir)
    dataset_audit = _audit_official_annotations(oia_dir, df_split, out_dir)
    df_official_test_patients = dataset_audit.pop("official_onsite_patients")
    logger.info("Dataset & MD5 audit complete. Computing bootstrap CIs (n_boot=%d)...", n_boot)

    # 2. Monocular evaluation (validation global threshold + test)
    y_val_true, y_val_prob, _ = _extract_predictions_arrays(df_val_pred, LABELS)
    global_val_info = _tune_global_threshold_on_val(y_val_true, y_val_prob)
    tau_global = global_val_info["global_threshold"]

    df_test_split = df_split[df_split["split"] == "test"][["image", "patient_id", "eye"]]
    df_test_merged = df_test_pred.merge(df_test_split, on="image", how="left")
    if df_test_merged["patient_id"].isna().any():
        raise ValueError("Failed to align some test_predictions.csv images with split CSV patient_id.")

    y_test_true, y_test_prob, y_test_pred_csv = _extract_predictions_arrays(df_test_merged, LABELS)
    test_pids = df_test_merged["patient_id"].to_numpy(dtype=np.int64)

    # Verify stored pred_* matches prob >= tuned_thresholds
    recomputed_pred_tuned = (y_test_prob >= tuned_thresholds).astype(np.int32)
    csv_pred_match = bool(np.array_equal(y_test_pred_csv, recomputed_pred_tuned))

    mono_settings = {
        "tuned": tuned_thresholds,
        "tau_0.5": 0.5,
        "global_val": tau_global,
    }
    mono_metrics = {}
    mono_boot_ci = {}
    for s_name, s_thresh in mono_settings.items():
        mono_metrics[s_name] = _compute_monocular_snapshot(y_test_true, y_test_prob, s_thresh, LABELS)
        mono_boot_ci[s_name] = patient_clustered_bootstrap_ci(
            test_pids,
            lambda idx, th=s_thresh: _compute_fast_snapshot(
                y_test_true[idx], y_test_prob[idx], th, LABELS
            ),
            n_boot=n_boot,
            seed=seed,
        )

    # Per-class posthoc table + bootstrap CI (@tuned and @0.5) in one fast vectorized pass
    def _per_class_metric_dict(idx: np.ndarray) -> dict[str, float]:
        snap_t = _compute_fast_snapshot(y_test_true[idx], y_test_prob[idx], tuned_thresholds, LABELS, include_per_class=True)
        snap_05 = _compute_fast_snapshot(y_test_true[idx], y_test_prob[idx], 0.5, LABELS, include_per_class=True)
        out: dict[str, float] = {}
        for lbl in LABELS:
            out[f"{lbl}_f1_tuned"] = snap_t[f"{lbl}_f1"]
            out[f"{lbl}_f1_05"] = snap_05[f"{lbl}_f1"]
            out[f"{lbl}_auc"] = snap_t[f"{lbl}_auc"]
            out[f"{lbl}_ap"] = snap_t[f"{lbl}_ap"]
            out[f"{lbl}_kappa_tuned"] = snap_t[f"{lbl}_kappa"]
            out[f"{lbl}_kappa_05"] = snap_05[f"{lbl}_kappa"]
            out[f"{lbl}_sens_tuned"] = snap_t[f"{lbl}_sens"]
            out[f"{lbl}_spec_tuned"] = snap_t[f"{lbl}_spec"]
            out[f"{lbl}_sens_05"] = snap_05[f"{lbl}_sens"]
            out[f"{lbl}_spec_05"] = snap_05[f"{lbl}_spec"]
        return out

    pc_ci = patient_clustered_bootstrap_ci(test_pids, _per_class_metric_dict, n_boot=n_boot, seed=seed)
    per_class_rows = []
    pred_t_full = (y_test_prob >= tuned_thresholds).astype(np.int32)
    pred_05_full = (y_test_prob >= 0.5).astype(np.int32)
    for c, lbl in enumerate(LABELS):
        yt_c = y_test_true[:, c]
        tp_t, tn_t, fp_t, fn_t, _, _ = _compute_sensitivity_specificity(yt_c, pred_t_full[:, c])
        tp_05, tn_05, fp_05, fn_05, _, _ = _compute_sensitivity_specificity(yt_c, pred_05_full[:, c])
        per_class_rows.append({
            "label": lbl,
            "disease_name": LABEL_NAMES[lbl],
            "support_pos": int(yt_c.sum()),
            "support_neg": int((1 - yt_c).sum()),
            "threshold_tuned": float(tuned_thresholds[c]),
            "tp_tuned": tp_t,
            "tn_tuned": tn_t,
            "fp_tuned": fp_t,
            "fn_tuned": fn_t,
            "f1_tuned": pc_ci[f"{lbl}_f1_tuned"]["point"],
            "f1_tuned_ci_low": pc_ci[f"{lbl}_f1_tuned"]["ci_low"],
            "f1_tuned_ci_high": pc_ci[f"{lbl}_f1_tuned"]["ci_high"],
            "precision_tuned": tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0.0,
            "sensitivity_tuned": pc_ci[f"{lbl}_sens_tuned"]["point"],
            "sensitivity_tuned_ci_low": pc_ci[f"{lbl}_sens_tuned"]["ci_low"],
            "sensitivity_tuned_ci_high": pc_ci[f"{lbl}_sens_tuned"]["ci_high"],
            "specificity_tuned": pc_ci[f"{lbl}_spec_tuned"]["point"],
            "specificity_tuned_ci_low": pc_ci[f"{lbl}_spec_tuned"]["ci_low"],
            "specificity_tuned_ci_high": pc_ci[f"{lbl}_spec_tuned"]["ci_high"],
            "kappa_tuned": pc_ci[f"{lbl}_kappa_tuned"]["point"],
            "auc_roc": pc_ci[f"{lbl}_auc"]["point"],
            "auc_roc_ci_low": pc_ci[f"{lbl}_auc"]["ci_low"],
            "auc_roc_ci_high": pc_ci[f"{lbl}_auc"]["ci_high"],
            "ap": pc_ci[f"{lbl}_ap"]["point"],
            "ap_ci_low": pc_ci[f"{lbl}_ap"]["ci_low"],
            "ap_ci_high": pc_ci[f"{lbl}_ap"]["ci_high"],
            "tp_05": tp_05,
            "tn_05": tn_05,
            "fp_05": fp_05,
            "fn_05": fn_05,
            "f1_05": pc_ci[f"{lbl}_f1_05"]["point"],
            "sensitivity_05": pc_ci[f"{lbl}_sens_05"]["point"],
            "specificity_05": pc_ci[f"{lbl}_spec_05"]["point"],
            "kappa_05": pc_ci[f"{lbl}_kappa_05"]["point"],
        })
    df_per_class = pd.DataFrame(per_class_rows)
    df_per_class.to_csv(out_dir / "per_class_posthoc_ci.csv", index=False)

    # 3. Patient-level aggregation on 1,000 On-site patients
    patient_level_eval = {}
    for agg_mode in ("domain_consistent", "naive_max_all"):
        df_pat_probs = aggregate_eye_probs_to_patient(df_test_merged, mode=agg_mode, labels=LABELS)
        merged_pat = df_official_test_patients.merge(df_pat_probs, on="patient_id", how="inner")
        assert len(merged_pat) == 1000, f"Expected 1000 On-site patients, got {len(merged_pat)}"
        y_pat_true = merged_pat[LABELS].to_numpy(dtype=np.int32)
        y_pat_prob = merged_pat[[f"prob_{lbl}" for lbl in LABELS]].to_numpy(dtype=np.float64)
        pat_pids = merged_pat["patient_id"].to_numpy(dtype=np.int64)

        mode_metrics = {}
        mode_ci = {}
        for th_key, th_val in [("tau_0.5", 0.5), ("tuned", tuned_thresholds)]:
            mode_metrics[th_key] = _compute_monocular_snapshot(y_pat_true, y_pat_prob, th_val, LABELS)
            mode_ci[th_key] = patient_clustered_bootstrap_ci(
                pat_pids,
                lambda idx, th=th_val, yt=y_pat_true, yp=y_pat_prob: _compute_fast_snapshot(
                    yt[idx], yp[idx], th, LABELS
                ),
                n_boot=n_boot,
                seed=seed,
            )
        patient_level_eval[agg_mode] = {
            "n_patients": int(len(merged_pat)),
            "metrics": mode_metrics,
            "bootstrap_95_ci": mode_ci,
        }

    # 4. Normal + disease conflict & exclusivity sensitivity
    normal_exclusivity_analysis = {
        "tuned": _analyze_normal_conflict(y_test_true, y_test_prob, tuned_thresholds, "tuned"),
        "tau_0.5": _analyze_normal_conflict(y_test_true, y_test_prob, 0.5, "tau_0.5"),
        "global_val": _analyze_normal_conflict(y_test_true, y_test_prob, tau_global, f"global_val ({tau_global:.2f})"),
    }

    summary: dict[str, Any] = {
        "metadata": {
            "oia_dir": str(oia_dir),
            "v4_zip": str(v4_zip),
            "n_boot": n_boot,
            "seed": seed,
            "labels": LABELS,
            "tuned_thresholds": thresholds_dict,
            "csv_pred_matches_prob_ge_threshold": csv_pred_match,
            "frozen_test_metrics_json_exact": {
                "macro_f1": test_metrics_exact["primary"]["macro_f1"],
                "macro_auc": test_metrics_exact["primary"]["macro_auc"],
                "macro_kappa": test_metrics_exact["primary"]["macro_kappa"],
                "micro_f1": test_metrics_exact["primary"]["micro_f1"],
                "oia_odir_auc_flat": test_metrics_exact["oia_odir_official"]["auc"],
                "oia_odir_final_score_05": test_metrics_exact["oia_odir_official"]["final_score_05"],
                "oia_odir_final_score_tuned": test_metrics_exact["oia_odir_official"]["final_score_tuned"],
            },
            "rounding_note": (
                "Probabilities in test_predictions.csv are rounded to 4 decimals by evaluate.py; "
                "therefore recomputed AUC values differ by ~1e-5 from unrounded test_metrics.json."
            ),
        },
        "dataset_audit": dataset_audit,
        "monocular_evaluation": {
            "n_eyes": int(len(y_test_true)),
            "n_patients": int(len(np.unique(test_pids))),
            "global_val_threshold": tau_global,
            "global_val_macro_f1": global_val_info["val_macro_f1"],
            "metrics": mono_metrics,
            "bootstrap_95_ci": mono_boot_ci,
        },
        "patient_level_evaluation": patient_level_eval,
        "normal_exclusivity_analysis": normal_exclusivity_analysis,
    }

    with open(out_dir / "posthoc_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_markdown_report(summary, df_per_class, out_dir / "posthoc_audit_report.md")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only post-hoc audit & patient-level evaluation for OIA-ODIR Series V4"
    )
    parser.add_argument("--oia-dir", type=str, default="D:/Proposal/OIA-ODIR", help="Path to official OIA-ODIR folder")
    parser.add_argument(
        "--v4-zip",
        type=str,
        default="D:/Project TA/Result/backup_v4_baseline_sqrt-20261128T124924Z-1-001.zip",
        help="Path to frozen V4 baseline backup zip archive",
    )
    parser.add_argument("--out-dir", type=str, default="results/posthoc_audit", help="Output directory for audit files")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap iterations (default 2000)")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed (default 42)")
    args = parser.parse_args()

    summary = run_posthoc_audit(
        oia_dir=Path(args.oia_dir),
        v4_zip=Path(args.v4_zip),
        out_dir=Path(args.out_dir),
        n_boot=args.n_boot,
        seed=args.seed,
    )

    cons = summary["dataset_audit"]["patient_label_consistency"]
    card = summary["dataset_audit"]["cardinality_and_exclusivity"]
    md5 = summary["dataset_audit"]["md5_duplicates"]
    pat_dom_05 = summary["patient_level_evaluation"]["domain_consistent"]["metrics"]["tau_0.5"]
    conf_t = summary["normal_exclusivity_analysis"]["tuned"]
    conf_05 = summary["normal_exclusivity_analysis"]["tau_0.5"]

    logger.info(
        "Patient-level label check: %d / %d (%.2f%%), %d mismatches",
        cons["exact_patient_matches"],
        cons["total_patients"],
        cons["patient_match_pct"],
        sum(v["mismatches"] for v in cons["per_split"].values()),
    )
    logger.info(
        "Label cardinality: %.4f | Multi-label eyes: %d / %d (%.2f%%)",
        card["label_cardinality"],
        card["multilabel_eyes_count"],
        card["valid_eyes"],
        card["multilabel_eyes_pct"],
    )
    logger.info(
        "MD5 duplicates: %d group(s), cross-split=%d",
        md5["n_duplicate_groups"],
        md5["n_cross_split_duplicate_groups"],
    )
    logger.info(
        "Patient-level domain_consistent @0.5: Final Score=%.4f (Kappa=%.4f, F1_micro=%.4f, AUC=%.4f)",
        pat_dom_05["odir_final_score"],
        pat_dom_05["odir_kappa_flat"],
        pat_dom_05["odir_f1_micro"],
        pat_dom_05["odir_auc_flat"],
    )
    logger.info(
        "Normal + disease conflicts (monocular): @tuned %d/%d (%.2f%%) | @0.5 %d/%d (%.2f%%)",
        conf_t["conflict_count"],
        conf_t["n_samples"],
        conf_t["conflict_pct"],
        conf_05["conflict_count"],
        conf_05["n_samples"],
        conf_05["conflict_pct"],
    )
    logger.info("Saved all post-hoc audit artifacts to %s", args.out_dir)


if __name__ == "__main__":
    main()
