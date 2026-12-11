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

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
import yaml

from eyevit5.constants import LABELS, LABEL_NAMES
from eyevit5.eval.thresholds import apply_platt_calibrator, load_calibrator
from eyevit5.models.classifier import ViT5Classifier
from eyevit5.xai.attn_grad import compute_attn_grad_cam
from eyevit5.xai.viz import plot_xai_panel, save_xai_visualization

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _load_and_prepare_rgb(img_path: Path, input_size: int) -> np.ndarray | None:
    if not img_path.exists():
        return None
    raw_bgr = cv2.imread(str(img_path))
    if raw_bgr is None:
        return None
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    if raw_rgb.shape[0] != input_size or raw_rgb.shape[1] != input_size:
        raw_rgb = cv2.resize(raw_rgb, (input_size, input_size), interpolation=cv2.INTER_LANCZOS4)
    return raw_rgb


def main():
    parser = argparse.ArgumentParser(description="Generate xAI heatmaps using Attention x Gradient")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best.pt", help="Path to checkpoint")
    parser.add_argument("--split", type=str, default="test", help="Split to sample from")
    parser.add_argument("--config", type=str, default="configs/v4.yaml", help="Path to config YAML")
    parser.add_argument("--thresholds", type=str, default=None, help="Path to thresholds (defaults to paths.thresholds in config)")
    parser.add_argument("--calibrator", type=str, default=None, help="Path to Platt calibrator JSON (defaults to paths.calibrator when calibration=platt)")
    parser.add_argument("--n-per-class", type=int, default=4, help="Samples to explain per class (default 4)")
    parser.add_argument("--agg", type=str, default="rollout", choices=["rollout", "last_block"], help="Aggregation mode")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save explanation panels")
    parser.add_argument(
        "--clean-out-dir",
        action="store_true",
        default=False,
        help="Remove existing .png files in out-dir before saving new explanations",
    )
    parser.add_argument("--device", type=str, default=None, help="Device to use")
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Running xAI with device: %s, aggregation: %s", device, args.agg)

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg.get("paths", {})
    split_file = Path(paths_cfg.get("split_file", "splits/split_seed42.csv"))
    proc_dir = Path(paths_cfg.get("processed_data_dir", "data/processed/224"))
    norm_path = Path(paths_cfg.get("norm_stats", "artifacts/norm_stats.json"))
    thresh_arg = args.thresholds or paths_cfg.get("thresholds", "artifacts/thresholds.json")
    thresh_path = Path(thresh_arg)
    out_dir = Path(args.out_dir if args.out_dir else (Path(paths_cfg.get("results_dir", "results")) / "xai"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.clean_out_dir:
        stale_pngs = list(out_dir.glob("*.png"))
        for old_png in stale_pngs:
            old_png.unlink()
        if stale_pngs:
            logger.info("Cleaned %d existing .png file(s) from %s", len(stale_pngs), out_dir)

    df_all = pd.read_csv(split_file)
    df_eval = df_all[df_all["split"] == args.split].reset_index(drop=True)
    excl = set(cfg.get("exclude_labels", []))
    base_labels = cfg.get("labels", LABELS)
    active_labels = [l for l in base_labels if l not in excl and l in df_eval.columns]
    if len(active_labels) < len(LABELS):
        df_eval = df_eval[[c for c in df_eval.columns if c not in LABELS or c in active_labels]].reset_index(drop=True)
        df_eval = df_eval[df_eval[active_labels].sum(axis=1) > 0].reset_index(drop=True)

    # Norm stats
    if norm_path.exists():
        with open(norm_path, "r") as f:
            stats = json.load(f)
        mean, std = stats["mean"], stats["std"]
    else:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    norm_transform = transforms.Normalize(mean=mean, std=std)

    # Load Model (must be in eval mode, fp32 for xAI; load ckpt first to auto-detect model_name)
    input_size = cfg.get("input_size", 224)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    model_name = ckpt.get("model_name") or ckpt.get("config", {}).get("model") or cfg.get("model", "vit5_small")
    logger.info("Instantiating xAI model '%s' (%d classes)...", model_name, len(active_labels))
    model = ViT5Classifier(
        num_labels=len(active_labels),
        drop=0.0,
        img_size=input_size,
        model_name=model_name,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Thresholds
    if thresh_path.exists():
        with open(thresh_path, "r") as f:
            th_dict = json.load(f)
        thresholds = [th_dict.get(lbl, 0.5) for lbl in active_labels]
        logger.info("Loaded validation-tuned thresholds from %s: %s", thresh_path, thresholds)
    else:
        thresholds = [0.5] * len(active_labels)
        logger.warning("Thresholds file not found at %s. Using default 0.5 for all classes.", thresh_path)

    # Optional Platt calibrator (used ONLY for candidate selection & displayed probability;
    # Attention x Gradient backward pass remains on raw pre-sigmoid logits s_c).
    tt_cfg = cfg.get("threshold_tuning", {})
    if args.calibrator:
        cal_path = Path(args.calibrator)
        if not cal_path.exists():
            raise FileNotFoundError(f"Calibrator file not found at {cal_path}")
    elif tt_cfg.get("calibration") == "platt":
        cal_path = Path(paths_cfg.get("calibrator", "artifacts/calibrator.json"))
    else:
        cal_path = None

    calibrator = None
    if cal_path is not None and cal_path.exists():
        calibrator = load_calibrator(cal_path)
        logger.info("Loaded Platt calibrator from %s for xAI sample selection & title probability.", cal_path)
    elif cal_path is not None:
        logger.warning("Calibrator configured (%s) but not found; using raw sigmoid probabilities.", cal_path)

    # First pass: find candidates per class (True Positives, False Positives/Negatives)
    logger.info("Scanning %s split (monocular mode) for sample candidates across %d classes...", args.split, len(active_labels))
    predictions = []
    with torch.no_grad():
        for i, row in df_eval.iterrows():
            img_name = str(row["image"])
            raw_rgb = _load_and_prepare_rgb(proc_dir / img_name, input_size)
            if raw_rgb is None:
                continue
            t_norm = norm_transform(transforms.ToTensor()(raw_rgb)).unsqueeze(0).to(device)
            logits = model(t_norm)

            if calibrator is not None:
                probs = apply_platt_calibrator(logits.cpu().numpy(), calibrator, labels=active_labels)[0]
            else:
                probs = torch.sigmoid(logits)[0].cpu().numpy()
            gt = row[active_labels].values.astype(int)
            pred = (probs >= np.asarray(thresholds)).astype(int)

            predictions.append({
                "idx": i,
                "image": img_name,
                "gt": gt,
                "prob": probs,
                "pred": pred,
            })

    # Select representative samples per class
    sample_indices = set()
    for c, lbl in enumerate(active_labels):
        # 1. High-confidence True Positives (gt=1, pred=1, highest prob)
        tp = [p for p in predictions if p["gt"][c] == 1 and p["pred"][c] == 1]
        tp.sort(key=lambda x: x["prob"][c], reverse=True)
        for item in tp[:max(1, args.n_per_class // 2)]:
            sample_indices.add((item["idx"], c, "TP"))

        # 2. False Positives (gt=0, pred=1, highest prob)
        fp = [p for p in predictions if p["gt"][c] == 0 and p["pred"][c] == 1]
        fp.sort(key=lambda x: x["prob"][c], reverse=True)
        for item in fp[:1]:
            sample_indices.add((item["idx"], c, "FP"))

        # 3. False Negatives (gt=1, pred=0, lowest prob)
        fn = [p for p in predictions if p["gt"][c] == 1 and p["pred"][c] == 0]
        fn.sort(key=lambda x: x["prob"][c])
        for item in fn[:1]:
            sample_indices.add((item["idx"], c, "FN"))

    logger.info("Selected %d sample explanations to generate...", len(sample_indices))

    for idx, c, outcome in sample_indices:
        cand = next(p for p in predictions if p["idx"] == idx)
        gt_active = [active_labels[j] for j in range(len(active_labels)) if cand["gt"][j] == 1]

        img_name = cand["image"]
        raw_rgb = _load_and_prepare_rgb(proc_dir / img_name, input_size)
        t_norm = norm_transform(transforms.ToTensor()(raw_rgb)).unsqueeze(0).to(device)

        attribution_grid = compute_attn_grad_cam(
            model=model,
            image_tensor=t_norm,
            target_class=c,
            aggregation=args.agg,
        )

        fig = plot_xai_panel(
            raw_rgb_image=raw_rgb,
            attribution_14x14=attribution_grid,
            image_id=img_name,
            target_class=active_labels[c],
            target_prob=float(cand["prob"][c]),
            ground_truth_labels=gt_active,
            alpha=0.45,
            aggregation_mode=args.agg,
        )

        out_file = out_dir / f"{active_labels[c]}_{outcome}_{Path(img_name).stem}.png"
        save_xai_visualization(fig, out_file)

    logger.info("Completed xAI generation. Heatmap panels saved to %s", out_dir)


if __name__ == "__main__":
    main()
