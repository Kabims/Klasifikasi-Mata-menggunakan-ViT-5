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

from eyevit5.eval.compare import generate_comparison_table

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate referential literature comparison table")
    parser.add_argument("--metrics", type=str, default=None, help="Path to test_metrics.json")
    parser.add_argument("--val-metrics", type=str, default=None, help="Optional path to val_metrics.json (Off-site)")
    parser.add_argument("--baselines", type=str, default="configs/literature_baselines.yaml", help="Path to baselines YAML")
    parser.add_argument("--out", type=str, default=None, help="Path to output markdown table")
    args = parser.parse_args()

    metrics_path = Path(args.metrics) if args.metrics else Path("results/test_metrics.json")
    val_metrics_path = Path(args.val_metrics) if args.val_metrics else None
    out_path = Path(args.out) if args.out else Path("results/comparison_table.md")

    table_md = generate_comparison_table(
        our_metrics_path=metrics_path,
        baselines_config_path=args.baselines,
        output_markdown_path=out_path,
        val_metrics_path=val_metrics_path,
    )
    print("\n" + table_md)


if __name__ == "__main__":
    main()
