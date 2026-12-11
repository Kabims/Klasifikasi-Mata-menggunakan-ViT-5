"""Multi-seed training, evaluation, and variance analysis script.

Executes ViT-5 Small training and test-split evaluation across multiple random seeds
(default: 42, 43, 44) on the exact same patient-level stratified split (splits/split_seed42.csv).
Computes and reports Mean ± Std for all primary evaluation metrics and per-class metrics.
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

# Bootstrap sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eyevit5.constants import LABELS, LABEL_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_cmd(cmd: List[str]) -> None:
    logger.info("Executing: %s", " ".join(cmd))
    res = subprocess.run(cmd, check=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}")


def main():
    parser = argparse.ArgumentParser(description="Run multi-seed training and compute Mean ± Std")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Random seeds to run (default: 42 43 44)")
    parser.add_argument("--config", type=str, default="configs/v4.yaml", help="Path to config YAML")
    parser.add_argument("--smoke", action="store_true", help="Run 1-epoch smoke test per seed")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; only evaluate existing seed checkpoints and aggregate")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda' or 'cpu')")
    parser.add_argument("--out-dir", type=str, default="results", help="Directory to save multi-seed summary")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_results = []
    seed_per_class = []

    for seed in args.seeds:
        run_name = f"seed{seed}"
        logger.info("==================================================")
        logger.info(" Processing Seed %d (Run: %s)", seed, run_name)
        logger.info("==================================================")

        # 1. Train
        if not args.eval_only:
            train_cmd = [
                sys.executable,
                "scripts/train.py",
                "--config", args.config,
                "--seed", str(seed),
                "--run-name", run_name,
            ]
            if args.smoke:
                train_cmd.append("--smoke")
            if args.device:
                train_cmd.extend(["--device", args.device])
            run_cmd(train_cmd)

        # 2. Evaluate
        eval_cmd = [
            sys.executable,
            "scripts/evaluate.py",
            "--config", args.config,
            "--run-name", run_name,
        ]
        if args.device:
            eval_cmd.extend(["--device", args.device])
        run_cmd(eval_cmd)

        # 3. Read metrics
        metric_file = out_dir / run_name / "test_metrics.json"
        class_metric_file = out_dir / run_name / "per_class_metrics.csv"

        if not metric_file.exists():
            raise FileNotFoundError(f"Missing evaluation metrics file: {metric_file}")

        with open(metric_file, "r") as f:
            m_data = json.load(f)
        prim = m_data.get("primary", m_data)
        seed_results.append({
            "seed": seed,
            "macro_f1": float(prim["macro_f1"]),
            "macro_auc": float(prim["macro_auc"]),
            "macro_kappa": float(prim["macro_kappa"]),
        })

        if class_metric_file.exists():
            df_c = pd.read_csv(class_metric_file)
            df_c["seed"] = seed
            seed_per_class.append(df_c)

    # 4. Aggregate primary metrics
    df_prim = pd.DataFrame(seed_results)
    agg_summary = {
        "seeds": args.seeds,
        "n_seeds": len(args.seeds),
        "primary_metrics": {
            "macro_f1": {
                "mean": float(df_prim["macro_f1"].mean()),
                "std": float(df_prim["macro_f1"].std(ddof=1)) if len(args.seeds) > 1 else 0.0,
                "values": df_prim["macro_f1"].tolist(),
            },
            "macro_auc": {
                "mean": float(df_prim["macro_auc"].mean()),
                "std": float(df_prim["macro_auc"].std(ddof=1)) if len(args.seeds) > 1 else 0.0,
                "values": df_prim["macro_auc"].tolist(),
            },
            "macro_kappa": {
                "mean": float(df_prim["macro_kappa"].mean()),
                "std": float(df_prim["macro_kappa"].std(ddof=1)) if len(args.seeds) > 1 else 0.0,
                "values": df_prim["macro_kappa"].tolist(),
            },
        },
    }

    # 5. Aggregate per-class metrics
    class_summary_rows = []
    if seed_per_class:
        all_class_df = pd.concat(seed_per_class, ignore_index=True)
        agg_per_class = {}
        for lbl in LABELS:
            sub = all_class_df[all_class_df["label"] == lbl]
            if sub.empty:
                continue
            c_name = LABEL_NAMES.get(lbl, lbl)
            f1_m, f1_s = sub["f1_score"].mean(), (sub["f1_score"].std(ddof=1) if len(args.seeds) > 1 else 0.0)
            auc_m, auc_s = sub["auc_roc"].mean(), (sub["auc_roc"].std(ddof=1) if len(args.seeds) > 1 else 0.0)
            kap_m, kap_s = sub["cohen_kappa"].mean(), (sub["cohen_kappa"].std(ddof=1) if len(args.seeds) > 1 else 0.0)
            prec_m = sub["precision"].mean()
            rec_m = sub["recall"].mean()

            agg_per_class[lbl] = {
                "name": c_name,
                "f1_mean": float(f1_m), "f1_std": float(f1_s),
                "auc_mean": float(auc_m), "auc_std": float(auc_s),
                "kappa_mean": float(kap_m), "kappa_std": float(kap_s),
                "precision_mean": float(prec_m),
                "recall_mean": float(rec_m),
            }
            class_summary_rows.append({
                "Label": lbl,
                "Penyakit": c_name,
                "F1-Score": f"{f1_m*100:.2f} ± {f1_s*100:.2f}%",
                "AUC-ROC": f"{auc_m*100:.2f} ± {auc_s*100:.2f}%",
                "Cohen's Kappa": f"{kap_m:.4f} ± {kap_s:.4f}",
                "Precision": f"{prec_m*100:.2f}%",
                "Recall": f"{rec_m*100:.2f}%",
            })
        agg_summary["per_class_metrics"] = agg_per_class

    # 6. Save JSON
    json_path = out_dir / "multi_seed_summary.json"
    with open(json_path, "w") as f:
        json.dump(agg_summary, f, indent=2)
    logger.info("Saved multi-seed summary JSON to %s", json_path)

    # 7. Generate Markdown Report
    pm = agg_summary["primary_metrics"]
    md_lines = [
        "# Ringkasan Hasil Multi-Seed (Mean ± Std)",
        f"**Seeds yang diuji**: `{args.seeds}` pada split yang sama (Patient-Level Split 70:20:10).",
        "",
        "### 1. Metrik Evaluasi Utama (Macro-Averaged)",
        "| Metrik Utama | Mean ± Std | Nilai per Seed |",
        "|---|---|---|",
        f"| **Macro F1-Score** | **{pm['macro_f1']['mean']*100:.2f} ± {pm['macro_f1']['std']*100:.2f}%** | {[round(v*100, 2) for v in pm['macro_f1']['values']]}% |",
        f"| **Macro AUC-ROC** | **{pm['macro_auc']['mean']*100:.2f} ± {pm['macro_auc']['std']*100:.2f}%** | {[round(v*100, 2) for v in pm['macro_auc']['values']]}% |",
        f"| **Cohen's Kappa** | **{pm['macro_kappa']['mean']:.4f} ± {pm['macro_kappa']['std']:.4f}** | {[round(v, 4) for v in pm['macro_kappa']['values']]} |",
        "",
        "### 2. Metrik per Kelas (Mean ± Std)",
        "| Label | Penyakit | F1-Score | AUC-ROC | Cohen's Kappa | Precision (Mean) | Recall (Mean) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in class_summary_rows:
        md_lines.append(f"| {row['Label']} | {row['Penyakit']} | {row['F1-Score']} | {row['AUC-ROC']} | {row['Cohen\'s Kappa']} | {row['Precision']} | {row['Recall']} |")

    md_content = "\n".join(md_lines) + "\n"
    md_path = out_dir / "multi_seed_summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    logger.info("Saved multi-seed summary Markdown to %s", md_path)

    print("\n" + md_content)


if __name__ == "__main__":
    main()
