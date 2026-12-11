import argparse
import json
import logging
import sys
from pathlib import Path

# Bootstrap sys.path to include project root and src/
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix, roc_curve
import torch
from torch.utils.data import DataLoader
import yaml

from eyevit5.constants import LABELS, LABEL_NAMES
from eyevit5.data.dataset import ODIRDataset
from eyevit5.data.transforms import get_transforms
from eyevit5.eval.metrics import compute_all_metrics, compute_calibration_metrics
from eyevit5.eval.thresholds import apply_platt_calibrator, load_calibrator
from eyevit5.models.classifier import ViT5Classifier
from eyevit5.train.engine import _forward_batch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def plot_roc_curves(y_true: np.ndarray, y_prob: np.ndarray, save_path: Path, labels_list: list[str] | None = None):
    """Plot ROC curves for each active class."""
    if labels_list is None:
        labels_list = list(LABELS)
    plt.figure(figsize=(10, 8), dpi=150)
    for c, lbl in enumerate(labels_list):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        if len(np.unique(yt)) >= 2:
            fpr, tpr, _ = roc_curve(yt, yp)
            name = LABEL_NAMES.get(lbl, lbl)
            plt.plot(fpr, tpr, lw=1.5, label=f"{name} ({lbl})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Chance")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title("ROC Curves per Class (Test Split)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(save_path), bbox_inches="tight")
    plt.close()
    logger.info("Saved ROC curves to %s", save_path)


def plot_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path, labels_list: list[str] | None = None):
    """Plot 2x4 grid of 2x2 confusion matrices for all active labels."""
    if labels_list is None:
        labels_list = list(LABELS)
    mcm = multilabel_confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=150)
    axes = axes.flatten()

    for c, lbl in enumerate(labels_list):
        ax = axes[c]
        cm = mcm[c]  # [[TN, FP], [FN, TP]]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        name = LABEL_NAMES.get(lbl, lbl)
        ax.set_title(f"{name} ({lbl})", fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Neg", "Pos"])
        ax.set_yticklabels(["Neg", "Pos"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black" if cm[i, j] < cm.max()/2 else "white")

    for k in range(len(labels_list), len(axes)):
        axes[k].axis("off")

    fig.suptitle("Multilabel One-vs-Rest Confusion Matrices", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(save_path), bbox_inches="tight")
    plt.close()
    logger.info("Saved confusion matrices to %s", save_path)


def plot_combined_confusion_matrix(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | np.ndarray | float,
    save_path: Path,
    labels_list: list[str] | None = None,
    use_calibrated_probs: bool = False,
):
    """Plot a single combined KxK confusion matrix (Actual Values vs Predicted Values)."""
    if labels_list is None:
        labels_list = list(LABELS)
    num_cls = len(labels_list)
    if isinstance(thresholds, (int, float)):
        taus_arr = np.full(num_cls, float(thresholds), dtype=np.float32)
    else:
        taus_arr = np.asarray(thresholds, dtype=np.float32)

    priority_base = ["H", "A", "M", "C", "G", "O", "D", "N"]
    priority_order_idx = [labels_list.index(k) for k in priority_base if k in labels_list]

    y_true_single = []
    y_pred_single = []
    for i in range(len(y_true)):
        true_active = np.where(y_true[i] == 1)[0]
        if len(true_active) == 0:
            continue
        true_c = next(idx for idx in priority_order_idx if idx in true_active)
        if use_calibrated_probs:
            pred_c = int(np.argmax(y_prob[i]))
        else:
            calibrated_scores = y_prob[i] / np.maximum(taus_arr, 1e-6)
            pred_c = int(np.argmax(calibrated_scores))
        y_true_single.append(true_c)
        y_pred_single.append(pred_c)

    cm_kxk = confusion_matrix(y_true_single, y_pred_single, labels=list(range(num_cls)))

    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    im = ax.imshow(cm_kxk, cmap="Blues")

    ax.set_title(
        f"Confusion Matrix Gabungan {num_cls} Kelas (Actual Values vs Predicted Values)",
        fontsize=14,
        fontweight="bold",
        pad=18,
    )
    ax.set_xlabel("Predicted Values", fontsize=13, fontweight="bold", labelpad=12)
    ax.set_ylabel("Actual Values", fontsize=13, fontweight="bold", labelpad=12)

    class_tick_labels = [f"{c}\n({LABEL_NAMES.get(c, c)})" for c in labels_list]
    ax.set_xticks(range(num_cls))
    ax.set_yticks(range(num_cls))
    ax.set_xticklabels(class_tick_labels, fontsize=9.5, fontweight="bold")
    ax.set_yticklabels([f"{c} ({LABEL_NAMES.get(c, c)})" for c in labels_list], fontsize=10, fontweight="bold")

    ax.set_xticks(np.arange(-0.5, num_cls, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, num_cls, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    max_val = cm_kxk.max() if cm_kxk.max() > 0 else 1
    for i in range(num_cls):
        row_sum = cm_kxk[i].sum()
        for j in range(num_cls):
            val = cm_kxk[i, j]
            pct = (val / row_sum * 100.0) if row_sum > 0 else 0.0
            txt_color = "white" if val > (max_val * 0.5) else "black"
            ax.text(j, i - 0.08, f"{val}", ha="center", va="center", color=txt_color, fontsize=14, fontweight="bold")
            ax.text(j, i + 0.25, f"({pct:.1f}%)", ha="center", va="center", color=txt_color, fontsize=8)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Jumlah Sampel")
    plt.tight_layout()
    plt.savefig(str(save_path), bbox_inches="tight")
    plt.close()
    logger.info("Saved combined confusion matrix to %s", save_path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ViT-5 Small on test split")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best.pt", help="Path to checkpoint")
    parser.add_argument("--split", type=str, default="test", help="Split to evaluate ('test' or 'val')")
    parser.add_argument("--config", type=str, default="configs/v4.yaml", help="Path to config YAML")
    parser.add_argument("--thresholds", type=str, default=None, help="Path to thresholds JSON (defaults to paths.thresholds in config)")
    parser.add_argument("--calibrator", type=str, default=None, help="Path to Platt calibrator JSON (defaults to paths.calibrator when calibration=platt)")
    parser.add_argument("--results-dir", type=str, default=None, help="Directory to save evaluation results")
    parser.add_argument("--device", type=str, default=None, help="Device to use")
    parser.add_argument("--run-name", type=str, default=None, help="Run name / subfolder (e.g. seed42)")
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Evaluating using device: %s", device)

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg.get("paths", {})
    split_file = Path(paths_cfg.get("split_file", "splits/split_seed42.csv"))
    proc_dir = Path(paths_cfg.get("processed_data_dir", "data/processed/224"))
    norm_path = Path(paths_cfg.get("norm_stats", "artifacts/norm_stats.json"))
    
    if args.run_name:
        results_dir = Path(args.results_dir if args.results_dir else (Path(paths_cfg.get("results_dir", "results")) / args.run_name))
        if args.ckpt == "checkpoints/best.pt":
            args.ckpt = f"checkpoints/{args.run_name}/best.pt"
    else:
        results_dir = Path(args.results_dir if args.results_dir else paths_cfg.get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(split_file)
    df_eval = df_all[df_all["split"] == args.split].reset_index(drop=True)
    excl = set(cfg.get("exclude_labels", []))
    base_labels = cfg.get("labels", LABELS)
    active_labels = [l for l in base_labels if l not in excl and l in df_eval.columns]
    if len(active_labels) < len(LABELS):
        df_eval = df_eval[[c for c in df_eval.columns if c not in LABELS or c in active_labels]].reset_index(drop=True)
        df_eval = df_eval[df_eval[active_labels].sum(axis=1) > 0].reset_index(drop=True)

    logger.info("Evaluating on split '%s' (%d samples, mode=monocular, %d classes: %s)", args.split, len(df_eval), len(active_labels), active_labels)

    # Norm stats
    if norm_path.exists():
        with open(norm_path, "r") as f:
            stats = json.load(f)
        mean, std = stats["mean"], stats["std"]
    else:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    input_size = cfg.get("input_size", 224)
    eval_transform = get_transforms("test", mean=mean, std=std, img_size=input_size)
    eval_dataset = ODIRDataset(df_eval, image_dir=proc_dir, transform=eval_transform, return_meta=True)
    eval_loader = DataLoader(eval_dataset, batch_size=16, shuffle=False)

    # Load Model (load ckpt first to auto-detect model_name)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    logger.info("Loading model weights from %s...", ckpt_path)
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    model_name = ckpt.get("model_name") or ckpt.get("config", {}).get("model") or cfg.get("model", "vit5_small")
    logger.info("Instantiating evaluation model '%s' (%d classes)...", model_name, len(active_labels))
    model = ViT5Classifier(
        num_labels=len(active_labels),
        drop=0.0,
        img_size=input_size,
        model_name=model_name,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Thresholds
    if args.thresholds:
        thresh_path = Path(args.thresholds)
    elif args.run_name and Path(f"artifacts/thresholds_{args.run_name}.json").exists():
        thresh_path = Path(f"artifacts/thresholds_{args.run_name}.json")
    else:
        thresh_path = Path(paths_cfg.get("thresholds", "artifacts/thresholds.json"))
    if thresh_path.exists():
        with open(thresh_path, "r") as f:
            th_dict = json.load(f)
        thresholds = [th_dict.get(lbl, 0.5) for lbl in active_labels]
        logger.info("Loaded validation-tuned thresholds from %s: %s", thresh_path, thresholds)
    else:
        thresholds = 0.5
        logger.warning("Thresholds file not found at %s. Using default 0.5.", thresh_path)

    # Calibrator resolution (REC-3 Platt calibration on pre-sigmoid logits)
    tt_cfg = cfg.get("threshold_tuning", {})
    if args.calibrator:
        cal_path = Path(args.calibrator)
        if not cal_path.exists():
            raise FileNotFoundError(f"Calibrator file not found at {cal_path}")
    elif tt_cfg.get("calibration") == "platt":
        if args.run_name and Path(f"artifacts/calibrator_{args.run_name}.json").exists():
            cal_path = Path(f"artifacts/calibrator_{args.run_name}.json")
        else:
            cal_path = Path(paths_cfg.get("calibrator", "artifacts/calibrator.json"))
    else:
        cal_path = None

    # Inference loop
    all_logits = []
    all_probs = []
    all_targets = []
    all_image_names = []

    with torch.no_grad():
        for images, targets, names in eval_loader:
            logits = _forward_batch(model, images, device)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_logits.append(logits.cpu().numpy())
            all_probs.append(probs)
            all_targets.append(targets.numpy())
            all_image_names.extend(names)

    y_logits = np.vstack(all_logits)
    y_prob_raw = np.vstack(all_probs)
    y_true = np.vstack(all_targets)

    raw_cal_metrics = compute_calibration_metrics(y_true, y_prob_raw, n_bins=10, labels=active_labels)
    use_calibrated_probs = False
    cal_summary = None
    if cal_path is not None and cal_path.exists():
        calibrator = load_calibrator(cal_path)
        y_prob = apply_platt_calibrator(y_logits, calibrator, labels=active_labels)
        platt_cal_metrics = compute_calibration_metrics(y_true, y_prob, n_bins=10, labels=active_labels)
        use_calibrated_probs = True
        cal_summary = {
            "method": calibrator.get("method", "platt"),
            "calibrator_path": str(cal_path),
            "raw_macro_ece": raw_cal_metrics["macro_ece"],
            "calibrated_macro_ece": platt_cal_metrics["macro_ece"],
            "raw_macro_brier": raw_cal_metrics["macro_brier"],
            "calibrated_macro_brier": platt_cal_metrics["macro_brier"],
        }
        logger.info(
            "Platt Calibration (%s): Macro ECE %.4f -> %.4f | Macro Brier %.4f -> %.4f",
            args.split,
            raw_cal_metrics["macro_ece"],
            platt_cal_metrics["macro_ece"],
            raw_cal_metrics["macro_brier"],
            platt_cal_metrics["macro_brier"],
        )
    else:
        if cal_path is not None:
            logger.warning("Calibrator configured (%s) but file missing; using raw sigmoid probabilities.", cal_path)
        y_prob = y_prob_raw

    y_pred = (y_prob >= np.asarray(thresholds)).astype(np.int32)

    # Compute metrics
    metrics = compute_all_metrics(y_true, y_prob, thresholds=thresholds, labels=active_labels)

    # Output filenames: keep canonical names for --split test, prefix 'val_' for --split val
    prefix = "" if args.split == "test" else f"{args.split}_"
    metrics_file = results_dir / f"{'test' if args.split == 'test' else args.split}_metrics.json"
    per_class_file = results_dir / f"{prefix}per_class_metrics.csv"
    preds_file = results_dir / f"{prefix}predictions.csv" if args.split != "test" else (results_dir / "test_predictions.csv")
    roc_file = results_dir / f"{prefix}roc_curves.png"
    cm_file = results_dir / f"{prefix}confusion_matrices.png"
    cm_combined_file = results_dir / f"{prefix}combined_confusion_matrix.png"

    # Save outputs
    # 1. metrics JSON
    out_metrics = {
        "split": args.split,
        "model": model_name,
        "mode": "monocular",
        "n_classes": len(active_labels),
        "labels": active_labels,
        "n_samples": len(eval_dataset),
        "primary": metrics["primary"],
        "diagnostic": metrics["diagnostic"],
        "oia_odir_official": metrics["oia_odir_official"],
    }
    if cal_summary is not None:
        out_metrics["calibration"] = cal_summary
    with open(metrics_file, "w") as f:
        json.dump(out_metrics, f, indent=2)

    # 2. per_class_metrics.csv
    metrics["per_class"].to_csv(per_class_file, index=False)

    # 3. predictions CSV
    pred_rows = []
    for i, name in enumerate(all_image_names):
        row = {"image": name}
        for c, lbl in enumerate(active_labels):
            row[f"gt_{lbl}"] = int(y_true[i, c])
            row[f"prob_{lbl}"] = round(float(y_prob[i, c]), 4)
            row[f"pred_{lbl}"] = int(y_pred[i, c])
        pred_rows.append(row)
    pd.DataFrame(pred_rows).to_csv(preds_file, index=False)

    # 4. Plots
    plot_roc_curves(y_true, y_prob, roc_file, labels_list=active_labels)
    plot_confusion_matrices(y_true, y_pred, cm_file, labels_list=active_labels)
    plot_combined_confusion_matrix(
        y_true,
        y_prob,
        thresholds,
        cm_combined_file,
        labels_list=active_labels,
        use_calibrated_probs=use_calibrated_probs,
    )

    # Print summary
    odir_m = metrics["oia_odir_official"]
    logger.info("=== EVALUATION SUMMARY (%s | MONOCULAR) ===", args.split.upper())
    logger.info("[Primary] Macro F1-Score: %.4f (%.2f%%)", metrics["primary"]["macro_f1"], metrics["primary"]["macro_f1"] * 100)
    logger.info("[Primary] Micro F1-Score (OIA-ODIR): %.4f (%.2f%%)", metrics["primary"]["micro_f1"], metrics["primary"]["micro_f1"] * 100)
    logger.info("[Primary] Macro AUC-ROC:  %.4f (%.2f%%)", metrics["primary"]["macro_auc"], metrics["primary"]["macro_auc"] * 100)
    logger.info("[Primary] Cohen's Kappa:  %.4f", metrics["primary"]["macro_kappa"])
    logger.info(
        "[OIA-ODIR Official @0.5] Kappa: %.4f | F1(micro): %.4f | F1(binary): %.4f | AUC: %.4f | Final-score: %.4f",
        odir_m["kappa_05"], odir_m["f1_micro_05"], odir_m["f1_binary_05"], odir_m["auc"], odir_m["final_score_05"],
    )
    logger.info(
        "[OIA-ODIR Official @Tuned] Kappa: %.4f | F1(micro): %.4f | F1(binary): %.4f | AUC: %.4f | Final-score: %.4f",
        odir_m["kappa_tuned"], odir_m["f1_micro_tuned"], odir_m["f1_binary_tuned"], odir_m["auc"], odir_m["final_score_tuned"],
    )
    logger.info("Per-class metrics:\n%s", metrics["per_class"][["label", "disease_name", "f1_score", "auc_roc", "cohen_kappa"]].to_string())


if __name__ == "__main__":
    main()
