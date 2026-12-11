import argparse
import logging
import sys
from pathlib import Path

# Bootstrap sys.path to include project root and src/
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eyevit5.data.labels import (
    _find_oia_odir_annotation_files,
    parse_labels,
    parse_oia_odir_monocular,
)
from eyevit5.data.split import make_splits
from eyevit5.data.resample import verify_no_leakage
from eyevit5.data.transforms import compute_norm_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Create patient-level multi-label split and train norm stats")
    parser.add_argument("--raw", type=str, default="data/raw/odir5k", help="Path to raw dataset directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train ratio (default 0.70)")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Val ratio (default 0.20)")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="Test ratio (default 0.10)")
    parser.add_argument("--out", type=str, default="splits/split_seed42.csv", help="Output path for split CSV")
    parser.add_argument("--norm-out", type=str, default="artifacts/norm_stats.json", help="Output path for norm stats JSON")
    parser.add_argument("--processed-dir", type=str, default="data/processed/224", help="Path to preprocessed 224x224 images")
    parser.add_argument("--exclude-labels", type=str, nargs="*", default=[], help="Optional label columns to exclude (e.g. H)")
    args = parser.parse_args()

    raw_path = Path(args.raw)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    is_oia_odir = False
    try:
        _find_oia_odir_annotation_files(raw_path)
        is_oia_odir = True
    except FileNotFoundError:
        is_oia_odir = False

    if is_oia_odir:
        logger.info("Detected official 3-folder OIA-ODIR structure in %s. Parsing monocular per-eye labels with official splits...", raw_path)
        split_df = parse_oia_odir_monocular(raw_path)

        if args.exclude_labels:
            from eyevit5.constants import LABELS
            drop_cols = [c for c in args.exclude_labels if c in split_df.columns]
            if drop_cols:
                split_df = split_df.drop(columns=drop_cols)
                remaining_lbls = [l for l in LABELS if l in split_df.columns]
                before_len = len(split_df)
                split_df = split_df[split_df[remaining_lbls].sum(axis=1) > 0].reset_index(drop=True)
                logger.info(
                    "Excluded labels %s: dropped %d rows (%d -> %d rows) | Remaining per split: train=%d, val=%d, test=%d",
                    drop_cols,
                    before_len - len(split_df),
                    before_len,
                    len(split_df),
                    int((split_df["split"] == "train").sum()),
                    int((split_df["split"] == "val").sum()),
                    int((split_df["split"] == "test").sum()),
                )
    else:
        logger.info("Parsing labels per eye from %s...", raw_path)
        labels_df = parse_labels(raw_path)

        if args.exclude_labels:
            from eyevit5.constants import LABELS
            drop_cols = [c for c in args.exclude_labels if c in labels_df.columns]
            if drop_cols:
                labels_df = labels_df.drop(columns=drop_cols)
                remaining_lbls = [l for l in LABELS if l in labels_df.columns]
                # Drop eyes whose ONLY label was the excluded class (so all remaining rows have >=1 active label)
                before_len = len(labels_df)
                labels_df = labels_df[labels_df[remaining_lbls].sum(axis=1) > 0].reset_index(drop=True)
                logger.info("Excluded labels %s: dropped %d single-label rows (%d -> %d rows)", drop_cols, before_len - len(labels_df), before_len, len(labels_df))

        logger.info(
            "Generating patient-level multi-label stratified split (%.0f:%.0f:%.0f, seed=%d)...",
            args.train_ratio * 100, args.val_ratio * 100, args.test_ratio * 100, args.seed
        )
        split_df = make_splits(
            labels_df,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )

    verify_no_leakage(
        split_df[split_df["split"] == "train"],
        split_df[split_df["split"] == "val"],
        split_df[split_df["split"] == "test"],
    )
    split_df.to_csv(out_path, index=False)
    logger.info("Saved split to %s (%d records)", out_path, len(split_df))

    # If processed images exist, compute norm stats from train split
    proc_dir = Path(args.processed_dir)
    if proc_dir.exists() and any(proc_dir.iterdir()):
        train_sub = split_df[split_df["split"] == "train"]
        train_names = train_sub["image"].tolist()
        logger.info("Computing per-channel Z-score normalization stats from %d train images...", len(train_names))
        compute_norm_stats(
            image_dir=proc_dir,
            image_names=train_names,
            output_path=args.norm_out,
        )
    else:
        logger.info("Processed images folder (%s) not found or empty. Skipping norm stats computation for now.", proc_dir)


if __name__ == "__main__":
    main()
