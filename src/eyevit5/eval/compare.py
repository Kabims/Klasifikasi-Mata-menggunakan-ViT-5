"""Generate referential comparison table against literature baselines (Table 2.2).

As defined in proposal §3.5 & Tabel 2.2:
Baselines are NOT retrained; numbers are cited referentially.
Explicit notes regarding data split protocol, label form (bilateral vs per-eye),
and classification tasks are appended.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


def _fmt(val: Optional[float]) -> str:
    return f"{val:.4f}" if val is not None else "–"


def generate_comparison_table(
    our_metrics_path: str | Path,
    baselines_config_path: str | Path,
    output_markdown_path: Optional[str | Path] = None,
    val_metrics_path: Optional[str | Path] = None,
) -> str:
    """Read test (and optional val/off-site) metrics and baseline YAML, produce Markdown tables."""
    our_metrics_path = Path(our_metrics_path)
    baselines_config_path = Path(baselines_config_path)

    with open(our_metrics_path, "r") as f:
        our_data = json.load(f)

    if val_metrics_path is None:
        candidate_val = our_metrics_path.parent / "val_metrics.json"
        if candidate_val.exists():
            val_metrics_path = candidate_val
    val_data = None
    if val_metrics_path is not None and Path(val_metrics_path).exists():
        with open(val_metrics_path, "r") as f:
            val_data = json.load(f)

    with open(baselines_config_path, "r") as f:
        baselines = yaml.safe_load(f)

    model_key = our_data.get("model", "vit5_small")
    model_disp = "ViT-5 Base" if model_key == "vit5_base" else "ViT-5 Small"
    n_classes = our_data.get("n_classes", 8)
    labels_used = our_data.get("labels", [])
    cls_note = f" ({n_classes} Kelas: {', '.join(labels_used)})" if (n_classes < 8 and labels_used) else ""

    # Extract our primary metrics (Test / On-site)
    our_f1 = our_data.get("primary", {}).get("macro_f1", 0.0) * 100
    our_micro_f1 = our_data.get("primary", {}).get("micro_f1", our_data.get("diagnostic", {}).get("micro_f1", 0.0)) * 100
    our_auc = our_data.get("primary", {}).get("macro_auc", 0.0) * 100
    our_kappa = our_data.get("primary", {}).get("macro_kappa", 0.0)

    rows = []
    # Add baselines
    for b in baselines.get("baselines", []):
        ref = b.get("reference", "")
        desc = b.get("approach_and_scenario", "")
        macro_f1_str = b.get("macro_f1_score", "–")
        micro_f1_str = b.get("micro_f1_score", b.get("f1_score", "–"))
        auc_str = b.get("auc_roc", "–")
        kappa_str = b.get("kappa", "–")
        rows.append(f"| {ref} | {desc} | {macro_f1_str} | {micro_f1_str} | {auc_str} | {kappa_str} |")

    # Add our model row(s)
    if val_data is not None:
        v_f1 = val_data.get("primary", {}).get("macro_f1", 0.0) * 100
        v_micro_f1 = val_data.get("primary", {}).get("micro_f1", val_data.get("diagnostic", {}).get("micro_f1", 0.0)) * 100
        v_auc = val_data.get("primary", {}).get("macro_auc", 0.0) * 100
        v_kap = val_data.get("primary", {}).get("macro_kappa", 0.0)
        rows.append(
            f"| **{model_disp} Monokular (Usulan — Off-site){cls_note}** | Fine-tuned {model_disp} (1-Mata, 224×224{cls_note}) pada OIA-ODIR Off-site Test Set (val) "
            f"| **{v_f1:.2f}%** | **{v_micro_f1:.2f}%** | **{v_auc:.2f}%** | **{v_kap:.4f}** |"
        )
        rows.append(
            f"| **{model_disp} Monokular (Usulan — On-site){cls_note}** | Fine-tuned {model_disp} (1-Mata, 224×224{cls_note}) pada OIA-ODIR On-site Test Set (test) "
            f"| **{our_f1:.2f}%** | **{our_micro_f1:.2f}%** | **{our_auc:.2f}%** | **{our_kappa:.4f}** |"
        )
    else:
        rows.append(
            f"| **{model_disp} (Usulan){cls_note}** | Fine-tuned {model_disp} (224×224{cls_note}) pada ODIR-5K (per-eye label, patient-level split) "
            f"| **{our_f1:.2f}%** | **{our_micro_f1:.2f}%** | **{our_auc:.2f}%** | **{our_kappa:.4f}** |"
        )

    table_md = [
        "# Tabel Perbandingan Performa dengan Literatur (Tabel 2.2 Proposal)",
        "",
        "| Rujukan | Pendekatan dan Skenario | Macro F1-Score | Micro F1-Score | AUC-ROC | Kappa |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "> **Catatan Metodologis Penting**:",
        "> 1. Nilai baseline pada tabel di atas dikutip secara referensial dari publikasi masing-masing dan **tidak dilatih ulang** dalam lingkungan eksperimen yang sama.",
        "> 2. Protokol pembagian data, representasi label (pemisahan citra mata independen vs masukan bilateral tingkat pasien), serta skenario klasifikasi (multi-label vs multiclass) berbeda antar penelitian.",
        "> 3. Evaluasi utama difokuskan pada **Macro F1-Score (utama)**, **Micro F1-Score** (mengikuti protokol resmi `Script/evaluation.py` / `ODIR_Metrics` pada vektor 1D *flatten* agar konsisten dan komparabel dengan baseline literatur OIA-ODIR seperti Li dkk. dan Ou dkk.), **Macro AUC-ROC**, serta **Cohen's Kappa**.",
    ]

    # Table 3 (Official OIA-ODIR Script/evaluation.py metrics)
    t3_baselines = baselines.get("oia_odir_table3_baselines", [])
    on_off = our_data.get("oia_odir_official")
    val_off = val_data.get("oia_odir_official") if val_data is not None else None
    if t3_baselines and (on_off is not None or val_off is not None):
        t3_rows = []
        for b in t3_baselines:
            t3_rows.append(
                f"| {b['model']} | {b['fusion']} | "
                f"{b['off_kappa']} | {b['off_f1']} | {b['off_auc']} | {b['off_final']} | "
                f"{b['on_kappa']} | {b['on_f1']} | {b['on_auc']} | {b['on_final']} |"
            )

        # Strict @0.5 (exact Script/evaluation.py protocol)
        off_v = val_off or {}
        on_v = on_off or {}
        model_prefix = f"{model_disp} Monokular{cls_note}"
        fusion_col = f"{model_disp} (1-Mata)"

        t3_rows.append(
            f"| **{model_prefix} (@0.5 Resmi)** | {fusion_col} | "
            f"**{_fmt(off_v.get('kappa_05'))}** | **{_fmt(off_v.get('f1_micro_05'))}** | **{_fmt(off_v.get('auc'))}** | **{_fmt(off_v.get('final_score_05'))}** | "
            f"**{_fmt(on_v.get('kappa_05'))}** | **{_fmt(on_v.get('f1_micro_05'))}** | **{_fmt(on_v.get('auc'))}** | **{_fmt(on_v.get('final_score_05'))}** |"
        )
        # Tuned thresholds per class on Off-site val
        t3_rows.append(
            f"| **{model_prefix} (@Tuned $\\tau_c$)** | {fusion_col} | "
            f"**{_fmt(off_v.get('kappa_tuned'))}** | **{_fmt(off_v.get('f1_micro_tuned'))}** | **{_fmt(off_v.get('auc'))}** | **{_fmt(off_v.get('final_score_tuned'))}** | "
            f"**{_fmt(on_v.get('kappa_tuned'))}** | **{_fmt(on_v.get('f1_micro_tuned'))}** | **{_fmt(on_v.get('auc'))}** | **{_fmt(on_v.get('final_score_tuned'))}** |"
        )

        table_md.extend([
            "",
            "---",
            "",
            "## Tabel Perbandingan Benchmark Resmi OIA-ODIR (Tabel 3 Paper Li dkk., arXiv:2102.07978v1)",
            "",
            "| Model / Rujukan | Fusion / Metode | Off-site Kappa | Off-site F1 | Off-site AUC | Off-site Final | On-site Kappa | On-site F1 | On-site AUC | On-site Final |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *t3_rows,
            "",
            "> **Catatan Metrik Resmi `Script/evaluation.py` (`ODIR_Metrics`)**:",
            "> 1. Pada skrip resmi OIA-ODIR, vektor target dan probabilitas diratakan (*flatten*) menjadi `(N×8,)` lalu dihitung `Kappa`, `F1 (average='micro')`, `AUC`, dan `Final-score = (Kappa + F1 + AUC) / 3`.",
            "> 2. Baris `@0.5 Resmi` memakai ambang batas baku `0.5` persis seperti `Script/evaluation.py`, sedangkan baris `@Tuned τ_c` memakai ambang batas per kelas hasil kalibrasi di Off-site (`val`).",
        ])

    content = "\n".join(table_md) + "\n"

    if output_markdown_path is not None:
        output_markdown_path = Path(output_markdown_path)
        output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_markdown_path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info("Saved comparison table to %s", output_markdown_path)

    return content
