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

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

from eyevit5.constants import LABELS, SEED
from eyevit5.data.dataset import ODIRDataset
from eyevit5.data.resample import rebalance_train, verify_no_leakage
from eyevit5.data.transforms import get_transforms
from eyevit5.eval.metrics import compute_all_metrics, compute_calibration_metrics
from eyevit5.eval.thresholds import apply_platt_calibrator, fit_platt_calibrator, tune_thresholds
from eyevit5.models.classifier import ViT5Classifier
from eyevit5.models.vit5_loader import PRETRAINED_URLS, ensure_pretrained_weights
from eyevit5.train.engine import build_optimizer, build_scheduler, evaluate_epoch, train_model
from eyevit5.train.losses import compute_pos_weights, get_loss_fn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train ViT-5 Small on ODIR-5K")
    parser.add_argument("--config", type=str, default="configs/v4.yaml", help="Path to config YAML")
    parser.add_argument("--smoke", action="store_true", help="Run 1-epoch smoke test on small subset (<= 64 images)")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda' or 'cpu')")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--pos-weight-mode", type=str, default=None, choices=["full", "sqrt", "none"], help="Mode for pos_weight in BCE ('full', 'sqrt', 'none')")
    parser.add_argument("--seed", type=int, default=None, help="Override seed from config (split file stays fixed)")
    parser.add_argument("--run-name", type=str, default=None, help="Sub-directory/suffix for checkpoints, results and thresholds (e.g. seed42)")
    parser.add_argument("--tune-only", action="store_true", help="Skip training; load existing best.pt and tune thresholds on val split")
    parser.add_argument("--num-workers", type=int, default=None, help="Number of DataLoader workers (defaults to 0 for Python 3.13+ or 2 for CUDA on older Python)")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else cfg.get("seed", SEED)
    set_seed(seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)

    # Resolve paths
    paths_cfg = cfg.get("paths", {})
    split_file = Path(paths_cfg.get("split_file", "splits/split_seed42.csv"))
    proc_dir = Path(paths_cfg.get("processed_data_dir", "data/processed/224"))
    norm_path = Path(paths_cfg.get("norm_stats", "artifacts/norm_stats.json"))
    ckpt_dir = Path(paths_cfg.get("checkpoint_dir", "checkpoints"))
    thresh_path = Path(paths_cfg.get("thresholds", "artifacts/thresholds.json"))
    calibrator_path = Path(paths_cfg.get("calibrator", "artifacts/calibrator.json"))
    pretrained_path = Path(paths_cfg.get("pretrained_weights", "weights/vit5_small_patch16_224.pth"))

    results_dir = Path(paths_cfg.get("results_dir", "results"))
    if args.run_name:
        ckpt_dir = ckpt_dir / args.run_name
        results_dir = results_dir / args.run_name
        thresh_path = thresh_path.with_name(f"{thresh_path.stem}_{args.run_name}{thresh_path.suffix}")
        calibrator_path = calibrator_path.with_name(f"{calibrator_path.stem}_{args.run_name}{calibrator_path.suffix}")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    thresh_path.parent.mkdir(parents=True, exist_ok=True)
    calibrator_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run: seed=%d, checkpoints=%s, results=%s, thresholds=%s", seed, ckpt_dir, results_dir, thresh_path)

    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found at {split_file}. Run scripts/make_splits.py first.")

    df_all = pd.read_csv(split_file)

    monitor = cfg.get("early_stopping", {}).get("monitor", "val_macro_f1")

    if args.smoke:
        logger.info("[SMOKE TEST MODE ENABLED]")
        df_train = df_all[df_all["split"] == "train"].head(32)
        df_val = df_all[df_all["split"] == "val"].head(16)
        max_epochs = 1
        min_epochs = 1
        patience = 1
        batch_size = 8
    else:
        df_train = df_all[df_all["split"] == "train"]
        df_val = df_all[df_all["split"] == "val"]
        max_epochs = args.epochs or cfg.get("epochs", {}).get("max", 50)
        min_epochs = cfg.get("epochs", {}).get("min", 10)
        patience = cfg.get("early_stopping", {}).get("patience", 5)
        batch_size = args.batch_size or cfg.get("batch_size", 16)

    # Normalization stats
    if norm_path.exists():
        with open(norm_path, "r") as f:
            stats = json.load(f)
        mean, std = stats["mean"], stats["std"]
        logger.info("Loaded dataset-specific Z-score stats: mean=%s, std=%s", mean, std)
    else:
        logger.warning("Norm stats not found at %s. Falling back to ImageNet stats.", norm_path)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

    # Leakage guard: patient/image sets must be disjoint across splits
    verify_no_leakage(
        df_all[df_all["split"] == "train"],
        df_all[df_all["split"] == "val"],
        df_all[df_all["split"] == "test"],
    )

    # Class re-balancing: TRAIN split only. Val is treated exactly like test
    # (no resampling, no augmentation).
    excl = set(cfg.get("exclude_labels", []))
    base_labels = cfg.get("labels", LABELS)
    active_labels = [l for l in base_labels if l not in excl and l in df_train.columns]
    if len(active_labels) < len(LABELS):
        df_train = df_train[[c for c in df_train.columns if c not in LABELS or c in active_labels]].reset_index(drop=True)
        df_val = df_val[[c for c in df_val.columns if c not in LABELS or c in active_labels]].reset_index(drop=True)
        df_train = df_train[df_train[active_labels].sum(axis=1) > 0].reset_index(drop=True)
        df_val = df_val[df_val[active_labels].sum(axis=1) > 0].reset_index(drop=True)

    rs_cfg = cfg.get("data_resampling", {})
    if not args.smoke:
        df_train = rebalance_train(
            df_train,
            undersample=rs_cfg.get("undersample"),
            oversample=rs_cfg.get("oversample"),
            seed=seed,
        )

    input_size = cfg.get("input_size", 224)
    logger.info("Pipeline mode: monocular (input_size=%d)", input_size)

    # Transforms
    train_augmentation = bool(cfg.get("train_augmentation", True))
    if not train_augmentation:
        logger.info(
            "Train augmentation disabled (train_augmentation=False); using deterministic resize + Z-score normalization"
        )
    train_transform = get_transforms(
        "train", mean=mean, std=std, img_size=input_size, augment=train_augmentation
    )
    val_transform = get_transforms("val", mean=mean, std=std, img_size=input_size)

    # Datasets and Loaders (with optional class-selective train augmentation)
    augment_only_classes = rs_cfg.get("augment_only_classes")
    train_dataset = ODIRDataset(
        df_train,
        image_dir=proc_dir,
        transform=train_transform,
        base_transform=val_transform,
        augment_only_classes=augment_only_classes,
    )
    val_dataset = ODIRDataset(df_val, image_dir=proc_dir, transform=val_transform)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.num_workers is not None:
        num_workers = args.num_workers
    else:
        # Avoid multiprocessing AssertionError on iterator __del__ in Python 3.13+
        num_workers = 0 if sys.version_info >= (3, 13) else (2 if device.type == "cuda" else 0)
    logger.info("DataLoader num_workers: %d", num_workers)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    # Compute class pos_weights from TRAIN split
    y_train = df_train[active_labels].values.astype(np.float32)
    pos_weight_mode = args.pos_weight_mode or cfg.get("pos_weight_mode", "full")
    pos_weights = compute_pos_weights(y_train, mode=pos_weight_mode).to(device)
    criterion = get_loss_fn(pos_weights=pos_weights, device=device)

    # Build model
    model_name = cfg.get("model", "vit5_small")
    default_wt = PRETRAINED_URLS.get(model_name, ("vit5_small_patch16_224.pth",))[0]
    pretrained_path = Path(paths_cfg.get("pretrained_weights", f"weights/{default_wt}"))
    drop_rate = cfg.get("dropout", 0.3)
    drop_path = cfg.get("drop_path", 0.05)

    if args.tune_only or args.smoke:
        pt_path = None
    elif pretrained_path.exists():
        pt_path = pretrained_path
    else:
        pt_path = ensure_pretrained_weights(model_name, pretrained_path)
        if pt_path is None:
            logger.warning("Pretrained weights unavailable for %s at %s. Proceeding with random weights.", model_name, pretrained_path)

    logger.info("Building classifier architecture: %s (mode=monocular, num_labels=%d)", model_name, len(active_labels))
    model = ViT5Classifier(
        num_labels=len(active_labels),
        drop=drop_rate,
        drop_path=drop_path,
        pretrained_path=pt_path,
        img_size=input_size,
        model_name=model_name,
    ).to(device)

    lr = args.lr or cfg.get("lr", 5.0e-5)
    lr_head_frozen = cfg.get("lr_head_frozen", 3.0e-4)
    freeze_epochs = 0 if args.smoke else cfg.get("freeze_epochs", 0)
    weight_decay = cfg.get("weight_decay", 0.003)
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    scheduler = build_scheduler(optimizer, max_epochs=max_epochs)

    log_csv = results_dir / "training_log.csv"
    with open(results_dir / "run_meta.json", "w") as f:
        json.dump(
            {"seed": seed, "model": model_name, "mode": "monocular",
             "input_size": input_size, "pos_weight_mode": pos_weight_mode, "lr": lr, "batch_size": batch_size,
             "freeze_epochs": freeze_epochs, "train_augmentation": train_augmentation, "data_resampling": rs_cfg,
             "n_train_rows": int(len(df_train)), "n_val_rows": int(len(df_val))},
            f, indent=2,
        )

    best_ckpt = ckpt_dir / "best.pt"
    if not args.tune_only:
        # Train
        result = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            min_epochs=min_epochs,
            max_epochs=max_epochs,
            patience=patience,
            monitor=monitor,
            save_dir=ckpt_dir,
            log_csv_path=log_csv,
            use_amp=(device.type == "cuda"),
            freeze_epochs=freeze_epochs,
            lr=lr,
            lr_head_frozen=lr_head_frozen,
            weight_decay=weight_decay,
            model_name=model_name,
            config=cfg,
        )
        best_ckpt = Path(result["best_checkpoint"])
    else:
        logger.info("[TUNE-ONLY MODE] Skipping training. Loading existing checkpoint from %s...", best_ckpt)

    # Post-training: load best model and tune thresholds on val set
    if best_ckpt.exists():
        logger.info("Loading best checkpoint for threshold tuning on validation set...")
        try:
            ckpt_data = torch.load(best_ckpt, map_location=device, weights_only=False)
        except TypeError:
            ckpt_data = torch.load(best_ckpt, map_location=device)

        model.load_state_dict(ckpt_data["model_state_dict"])
        model.eval()

        _, _, y_val_true, y_val_prob_raw, y_val_logits = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            return_logits=True,
        )

        tt_cfg = cfg.get("threshold_tuning", {})
        cal_method = tt_cfg.get("calibration")
        if cal_method == "platt":
            raw_cal = compute_calibration_metrics(y_val_true, y_val_prob_raw, n_bins=10, labels=active_labels)
            calibrator = fit_platt_calibrator(
                y_true=y_val_true,
                logits=y_val_logits,
                labels=active_labels,
                l2=float(tt_cfg.get("platt_l2", 1e-2)),
                save_path=calibrator_path,
            )
            y_val_prob_for_tuning = apply_platt_calibrator(y_val_logits, calibrator, labels=active_labels)
            platt_cal = compute_calibration_metrics(y_val_true, y_val_prob_for_tuning, n_bins=10, labels=active_labels)
            logger.info(
                "Platt Calibration (val): Macro ECE %.4f -> %.4f | Macro Brier %.4f -> %.4f",
                raw_cal["macro_ece"],
                platt_cal["macro_ece"],
                raw_cal["macro_brier"],
                platt_cal["macro_brier"],
            )
        else:
            y_val_prob_for_tuning = y_val_prob_raw

        bootstrap_iters = int(tt_cfg.get("bootstrap_iters", 0))
        val_patient_ids = (
            df_val["patient_id"].values
            if (bootstrap_iters > 0 and "patient_id" in df_val.columns and len(df_val) == len(y_val_true))
            else None
        )

        tuned_thresh = tune_thresholds(
            y_val_true=y_val_true,
            y_val_prob=y_val_prob_for_tuning,
            grid_start=tt_cfg.get("grid_start", 0.05),
            grid_end=tt_cfg.get("grid_end", 0.95),
            grid_steps=tt_cfg.get("grid_steps", 91),
            min_precision=tt_cfg.get("min_precision", 0.0),
            save_path=thresh_path,
            labels=active_labels,
            tie_breaker=tt_cfg.get("tie_breaker", "first"),
            plateau_eps=float(tt_cfg.get("plateau_eps", 0.005)),
            bootstrap_iters=bootstrap_iters,
            bootstrap_agg=tt_cfg.get("bootstrap_agg", "logit_mean"),
            patient_ids=val_patient_ids,
            seed=seed,
        )
        logger.info("Tuned per-class thresholds on val set: %s", tuned_thresh)
    else:
        logger.error("Checkpoint not found at %s. Cannot tune thresholds.", best_ckpt)


if __name__ == "__main__":
    main()
