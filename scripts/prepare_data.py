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

from eyevit5.data.preprocess import preprocess_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Preprocess ODIR-5K fundus images (crop FOV + resize 224x224)")
    parser.add_argument("--raw", type=str, default="data/raw/odir5k", help="Path to raw dataset directory")
    parser.add_argument("--out", type=str, default="data/processed/224", help="Path to output processed images directory")
    parser.add_argument("--target-size", type=int, default=224, help="Target image resolution (default 224)")
    parser.add_argument("--threshold", type=int, default=10, help="Grayscale FOV crop threshold (default 10)")
    parser.add_argument("--margin", type=int, default=5, help="Crop margin (default 5)")
    args = parser.parse_args()

    raw_path = Path(args.raw)
    out_path = Path(args.out)

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset path does not exist: {raw_path}\n"
            f"Please verify data is present (e.g. from /content/drive/MyDrive/ODIR-5K on Google Colab)."
        )

    # Recursively find all raw image files in raw_path
    logger.info("Scanning for fundus images in %s...", raw_path)
    image_map = {}
    for p in raw_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            # Prioritize files in 'training' or 'train' directories if duplicates occur
            if p.name not in image_map or "train" in str(p).lower():
                image_map[p.name] = p

    if not image_map:
        raise FileNotFoundError(
            f"No image files (.jpg/.png) found in {raw_path} (searched recursively). "
            "Please check that data is present or unzipped properly."
        )

    logger.info("Found %d unique raw images across %s. Preprocessing to %s...", len(image_map), raw_path, out_path)
    res = preprocess_dataset(
        image_dir=raw_path,
        output_dir=out_path,
        image_map=image_map,
        target_size=args.target_size,
        threshold=args.threshold,
        margin=args.margin,
    )
    n_success = sum(res.values())
    logger.info("Preprocessing finished. %d / %d images successfully preprocessed.", n_success, len(image_map))


if __name__ == "__main__":
    main()
