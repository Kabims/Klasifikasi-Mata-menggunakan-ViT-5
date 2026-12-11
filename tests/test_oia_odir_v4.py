"""Unit tests for the 4-variant Monocular V4 (pos_weight=sqrt, monitor=val_macro_f1) pipeline."""

import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from eyevit5.constants import LABELS, NUM_LABELS
from eyevit5.data.dataset import ODIRDataset
from eyevit5.data.labels import _oia_odir_keywords_to_labels, parse_oia_odir_monocular
from eyevit5.data.resample import rebalance_train, verify_no_leakage
from eyevit5.eval.compare import generate_comparison_table
from eyevit5.eval.metrics import compute_all_metrics, compute_odir_official_metrics


def test_compute_odir_official_metrics():
    """Verify ODIR official metric keys and summary formulas match compute_all_metrics."""
    np.random.seed(42)
    y_true = np.random.binomial(1, 0.25, size=(40, NUM_LABELS))
    y_prob = np.random.uniform(0.0, 1.0, size=(40, NUM_LABELS))

    m = compute_odir_official_metrics(y_true, y_prob, thresholds=0.5)
    expected_keys = {
        "auc",
        "kappa_05", "f1_micro_05", "f1_binary_05", "final_score_05", "final_score_binary_05",
        "kappa_tuned", "f1_micro_tuned", "f1_binary_tuned", "final_score_tuned", "final_score_binary_tuned",
    }
    assert expected_keys.issubset(set(m.keys()))
    assert np.isclose(m["final_score_05"], (m["kappa_05"] + m["f1_micro_05"] + m["auc"]) / 3.0)
    assert np.isclose(m["final_score_05"], m["final_score_tuned"])

    res = compute_all_metrics(y_true, y_prob, thresholds=0.5)
    assert "oia_odir_official" in res
    assert "macro_f1" in res["primary"]
    assert "micro_f1" in res["primary"]


def test_parse_oia_odir_monocular_rules(tmp_path):
    """Verify OIA-ODIR keyword rules, official 3-folder monocular parsing, and comparison table."""
    assert _oia_odir_keywords_to_labels("anterior segment image") is None
    assert _oia_odir_keywords_to_labels("no fundus image，low image quality") is None
    assert _oia_odir_keywords_to_labels("lens dust，normal fundus") == {
        "N": 1, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0
    }
    assert _oia_odir_keywords_to_labels("optic disk photographically invisible，image offset") == {
        "N": 1, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0
    }
    assert _oia_odir_keywords_to_labels("moderate non proliferative retinopathy，macular epiretinal membrane") == {
        "N": 0, "D": 1, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 1
    }
    assert _oia_odir_keywords_to_labels("drusen") == {
        "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 1
    }
    assert _oia_odir_keywords_to_labels("hypertensive retinopathy, lens dust") == {
        "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 1, "M": 0, "O": 0
    }
    assert _oia_odir_keywords_to_labels("pathological myopia") == {
        "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 1, "O": 0
    }

    raw_root = tmp_path / "OIA-ODIR"
    proc_dir = tmp_path / "processed_224"
    proc_dir.mkdir(parents=True)

    splits_data = [
        ("Training Set", "training annotation (English).xlsx", [
            (0, "0_left.jpg", "0_right.jpg", "normal fundus", "moderate non proliferative retinopathy，macular epiretinal membrane"),
            (1, "1_left.jpg", "1_right.jpg", "anterior segment image", "hypertensive retinopathy，cataract"),
        ]),
        ("Off-site Test Set", "off-site test annotation (English).xlsx", [
            (2, "2_left.jpg", "2_right.jpg", "no fundus image", "glaucoma"),
        ]),
        ("On-site Test Set", "on-site test annotation (English).xlsx", [
            (3, "3_left.jpg", "3_right.jpg", "drusen", "age-related macular degeneration, pathological myopia"),
        ]),
    ]

    for folder_name, fname, entries in splits_data:
        ann_dir = raw_root / folder_name / "Annotation"
        ann_dir.mkdir(parents=True)
        rows = []
        for pid, l_img, r_img, l_kw, r_kw in entries:
            blank = np.full((32, 32, 3), 120, dtype=np.uint8)
            cv2.imwrite(str(proc_dir / l_img), blank)
            cv2.imwrite(str(proc_dir / r_img), blank)
            rows.append({
                "ID": pid,
                "Patient Age": 60,
                "Patient Sex": "Female",
                "Left-Fundus": l_img,
                "Right-Fundus": r_img,
                "Left-Diagnostic Keywords": l_kw,
                "Right-Diagnostic Keywords": r_kw,
                "N": 0, "D": 0, "G": 0, "C": 0, "A": 0, "H": 0, "M": 0, "O": 0,
            })
        pd.DataFrame(rows).to_excel(ann_dir / fname, index=False, engine="openpyxl")

    # Also add a Chinese annotation file that must be ignored in favor of English
    pd.DataFrame([{"ID": 999}]).to_excel(
        raw_root / "Training Set" / "Annotation" / "training annotation (Chinese).xlsx",
        index=False,
        engine="openpyxl",
    )

    df = parse_oia_odir_monocular(raw_root)
    assert list(df.columns) == ["image", "patient_id", "eye", "split", *LABELS]
    assert len(df) == 6
    assert (df["split"] == "train").sum() == 3
    assert (df["split"] == "val").sum() == 1
    assert (df["split"] == "test").sum() == 2

    verify_no_leakage(
        df[df["split"] == "train"],
        df[df["split"] == "val"],
        df[df["split"] == "test"],
    )

    r0 = df[df["image"] == "0_right.jpg"].iloc[0]
    assert r0["D"] == 1 and r0["O"] == 1 and r0["N"] == 0
    d3l = df[df["image"] == "3_left.jpg"].iloc[0]
    assert d3l["O"] == 1 and d3l["A"] == 0

    ds = ODIRDataset(df, image_dir=proc_dir, return_meta=True)
    img_t, lbl_t, _ = ds[0]
    assert img_t.shape == (3, 32, 32)
    assert lbl_t.shape == (NUM_LABELS,)

    # Verify monocular comparison table output includes Macro F1-Score & Micro F1-Score
    val_metrics_p = tmp_path / "val_metrics.json"
    test_metrics_p = tmp_path / "test_metrics.json"
    sample_payload = {
        "split": "test",
        "model": "vit5_small",
        "mode": "monocular",
        "n_classes": 8,
        "labels": list(LABELS),
        "primary": {"macro_f1": 0.65, "micro_f1": 0.78, "macro_auc": 0.89, "macro_kappa": 0.52},
        "oia_odir_official": {
            "auc": 0.895,
            "kappa_05": 0.501, "f1_micro_05": 0.880, "f1_binary_05": 0.640,
            "final_score_05": 0.7587, "final_score_binary_05": 0.6787,
            "kappa_tuned": 0.515, "f1_micro_tuned": 0.885, "f1_binary_tuned": 0.655,
            "final_score_tuned": 0.7650, "final_score_binary_tuned": 0.6883,
        },
    }
    test_metrics_p.write_text(json.dumps(sample_payload), encoding="utf-8")
    val_payload = {
        **sample_payload,
        "split": "val",
        "primary": {"macro_f1": 0.67, "micro_f1": 0.80, "macro_auc": 0.90, "macro_kappa": 0.54},
    }
    val_metrics_p.write_text(json.dumps(val_payload), encoding="utf-8")

    baselines_yaml = Path(__file__).resolve().parent.parent / "configs" / "literature_baselines.yaml"
    md = generate_comparison_table(
        our_metrics_path=test_metrics_p,
        baselines_config_path=baselines_yaml,
        output_markdown_path=tmp_path / "comparison_table.md",
    )
    assert "| Rujukan | Pendekatan dan Skenario | Macro F1-Score | Micro F1-Score | AUC-ROC | Kappa |" in md
    assert "ViT-5 Small Monokular" in md
    assert "**67.00%** | **80.00%**" in md
    assert "**65.00%** | **78.00%**" in md
    assert "Tabel Perbandingan Benchmark Resmi OIA-ODIR" in md
    assert "SE-ResNeXt-50" in md


def test_v4_variants_configs_notebooks_and_resampling(tmp_path):
    """Verify exact 5 active V4-series configs, 5 Colab notebooks, and resampling."""
    root_dir = Path(__file__).resolve().parent.parent

    assert sorted(p.name for p in (root_dir / "configs").glob("*.yaml")) == [
        "literature_baselines.yaml",
        "v4.yaml",
        "v4_1_no_aug_no_resampling.yaml",
        "v4_2_no_h.yaml",
        "v4_3_no_h_o.yaml",
        "v4_5_aug_resampled.yaml",
    ]
    assert sorted(p.name for p in root_dir.glob("*.ipynb")) == [
        "run_on_colabV4.ipynb",
        "run_on_colab_v4_1.ipynb",
        "run_on_colab_v4_2.ipynb",
        "run_on_colab_v4_3.ipynb",
        "run_on_colab_v4_5.ipynb",
    ]

    expected_specs = {
        "configs/v4.yaml": {
            "notebook": "run_on_colabV4.ipynb",
            "backup_dir": "backup_v4_baseline_sqrt",
            "header_token": "4 skenario studi ablasi terkontrol seri V4",
            "labels": ["N", "D", "G", "C", "A", "H", "M", "O"],
            "exclude_labels": [],
            "pos_weight_mode": "sqrt",
            "undersample": {},
            "oversample": {},
            "augment_only_classes": None,
            "train_augmentation": True,
            "split_file": "splits/split_oia_odir_8class.csv",
        },
        "configs/v4_1_no_aug_no_resampling.yaml": {
            "notebook": "run_on_colab_v4_1.ipynb",
            "backup_dir": "backup_v4_1_no_aug_no_resampling",
            "header_token": "Eksperimen V4.1",
            "labels": ["N", "D", "G", "C", "A", "H", "M", "O"],
            "exclude_labels": [],
            "pos_weight_mode": "sqrt",
            "undersample": {},
            "oversample": {},
            "augment_only_classes": None,
            "train_augmentation": False,
            "split_file": "splits/split_oia_odir_8class.csv",
        },
        "configs/v4_2_no_h.yaml": {
            "notebook": "run_on_colab_v4_2.ipynb",
            "backup_dir": "backup_v4_2_no_h",
            "header_token": "4 skenario studi ablasi terkontrol seri V4",
            "labels": ["N", "D", "G", "C", "A", "M", "O"],
            "exclude_labels": ["H"],
            "pos_weight_mode": "sqrt",
            "undersample": {},
            "oversample": {},
            "augment_only_classes": None,
            "train_augmentation": True,
            "split_file": "splits/split_oia_odir_7class_no_h.csv",
        },
        "configs/v4_3_no_h_o.yaml": {
            "notebook": "run_on_colab_v4_3.ipynb",
            "backup_dir": "backup_v4_3_no_h_o",
            "header_token": "4 skenario studi ablasi terkontrol seri V4",
            "labels": ["N", "D", "G", "C", "A", "M"],
            "exclude_labels": ["H", "O"],
            "pos_weight_mode": "sqrt",
            "undersample": {},
            "oversample": {},
            "augment_only_classes": None,
            "train_augmentation": True,
            "split_file": "splits/split_oia_odir_6class_no_h_o.csv",
        },
        "configs/v4_5_aug_resampled.yaml": {
            "notebook": "run_on_colab_v4_5.ipynb",
            "backup_dir": "backup_v4_5_aug_resampled",
            "header_token": "Eksperimen V4.5",
            "labels": ["N", "D", "G", "C", "A", "H", "M", "O"],
            "exclude_labels": [],
            "pos_weight_mode": "sqrt",
            "undersample": {"N": 0.75},
            "oversample": {"H": 4, "M": 2, "A": 2, "G": 2, "C": 2},
            "augment_only_classes": None,
            "train_augmentation": True,
            "split_file": "splits/split_oia_odir_8class.csv",
        },
    }

    for rel_path, spec in expected_specs.items():
        cfg = yaml.safe_load((root_dir / rel_path).read_text(encoding="utf-8"))
        assert cfg["mode"] == "monocular"
        assert cfg["model"] == "vit5_small"
        assert cfg["input_size"] == 224
        assert cfg["seed"] == 42
        assert cfg["labels"] == spec["labels"]
        assert cfg["exclude_labels"] == spec["exclude_labels"]
        assert cfg["pos_weight_mode"] == spec["pos_weight_mode"]
        assert cfg["early_stopping"] == {"patience": 8, "monitor": "val_macro_f1", "min_epochs": 15}
        assert cfg["epochs"] == {"min": 15, "max": 50}
        assert cfg["threshold_tuning"] == {
            "grid_start": 0.05,
            "grid_end": 0.98,
            "grid_steps": 94,
            "min_precision": 0.15,
        }
        assert cfg["data_resampling"]["undersample"] == spec["undersample"]
        assert cfg["data_resampling"]["oversample"] == spec["oversample"]
        assert cfg["data_resampling"].get("augment_only_classes") == spec["augment_only_classes"]
        assert bool(cfg.get("train_augmentation", True)) is spec["train_augmentation"]
        if rel_path == "configs/v4_1_no_aug_no_resampling.yaml":
            assert cfg["train_augmentation"] is False
        elif rel_path == "configs/v4_5_aug_resampled.yaml":
            assert cfg["train_augmentation"] is True
        assert cfg["paths"]["split_file"] == spec["split_file"]
        assert cfg["paths"]["pretrained_weights"] == "weights/vit5_small_patch16_224.pth"

        # Validate corresponding notebook
        nb = json.loads((root_dir / spec["notebook"]).read_text(encoding="utf-8"))
        assert len(nb["cells"]) >= 36
        assert any(
            c["cell_type"] == "code"
            and f"scripts/train.py --config {rel_path}" in "".join(c["source"])
            and "--smoke" not in "".join(c["source"])
            and "--tune-only" not in "".join(c["source"])
            for c in nb["cells"]
        ), f"Missing full-training code cell in {spec['notebook']}"
        full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
        assert rel_path in full_src
        assert spec["backup_dir"] in full_src
        assert "--mode" not in full_src
        assert spec["header_token"] in full_src
        assert "val_macro_f1" in full_src
        assert "val_micro_f1" in full_src
        assert "per_class_metrics.csv" in full_src
        if rel_path in ("configs/v4_1_no_aug_no_resampling.yaml", "configs/v4_5_aug_resampled.yaml"):
            assert "configs/v4.yaml" not in full_src
            assert "backup_v4_baseline_sqrt" not in full_src
            assert "train_augmentation" in full_src
            assert "results/xai/*.png" in full_src
            assert "--clean-out-dir" in full_src
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                py_lines = []
                in_shell_cont = False
                for line in "".join(c["source"]).splitlines():
                    stripped = line.lstrip()
                    if in_shell_cont:
                        in_shell_cont = line.rstrip().endswith("\\")
                        continue
                    if stripped.startswith(("!", "%")):
                        in_shell_cont = line.rstrip().endswith("\\")
                        continue
                    py_lines.append(line)
                ast.parse("\n".join(py_lines))

    # Synthetic monocular DataFrame covering 8-class resampling (V4.1), 7-class (V4.2), 6-class (V4.3)
    proc_dir = tmp_path / "proc"
    proc_dir.mkdir(parents=True)
    rows = []
    specs_rows = [
        ("0_left.jpg",  0, "left",  {"N": 1}),
        ("0_right.jpg", 0, "right", {"N": 1}),
        ("1_left.jpg",  1, "left",  {"N": 1}),
        ("1_right.jpg", 1, "right", {"N": 1}),
        ("2_left.jpg",  2, "left",  {"H": 1}),            # H-only: dropped for V4.2 & V4.3
        ("2_right.jpg", 2, "right", {"D": 1, "H": 1}),    # D+H: kept as D=1
        ("3_left.jpg",  3, "left",  {"O": 1}),            # O-only: kept for V4.2, dropped for V4.3
        ("3_right.jpg", 3, "right", {"M": 1}),
    ]
    for img_name, pid, eye, pos_map in specs_rows:
        cv2.imwrite(str(proc_dir / img_name), np.full((32, 32, 3), 110, dtype=np.uint8))
        row = {"image": img_name, "patient_id": pid, "eye": eye, "split": "train"}
        for l in LABELS:
            row[l] = pos_map.get(l, 0)
        rows.append(row)
    df_mono = pd.DataFrame(rows)

    # V4.1 8-class resampling
    df_8_rs = rebalance_train(
        df_mono,
        undersample={"N": 0.75},
        oversample={"H": 4, "M": 2, "A": 2, "G": 2, "C": 2},
        seed=42,
    )
    assert int(df_8_rs["N"].sum()) == 3
    assert int(df_8_rs["H"].sum()) == 8
    assert int(df_8_rs["M"].sum()) == 2
    ds_8 = ODIRDataset(df_8_rs, image_dir=proc_dir)
    img_8, y_8 = ds_8[0]
    assert img_8.shape == (3, 32, 32)
    assert y_8.shape == (8,)

    # V4.2 7-class exclusion (["H"])
    df_7 = df_mono.drop(columns=["H"])
    lbls_7 = [l for l in LABELS if l != "H"]
    df_7 = df_7[df_7[lbls_7].sum(axis=1) > 0].reset_index(drop=True)
    assert "2_left.jpg" not in df_7["image"].tolist()
    assert len(df_7) == 7
    ds_7 = ODIRDataset(df_7, image_dir=proc_dir)
    _, y_7 = ds_7[0]
    assert y_7.shape == (7,)

    # V4.3 6-class exclusion (["H", "O"])
    df_6 = df_mono.drop(columns=["H", "O"])
    lbls_6 = [l for l in LABELS if l not in ("H", "O")]
    df_6 = df_6[df_6[lbls_6].sum(axis=1) > 0].reset_index(drop=True)
    assert "2_left.jpg" not in df_6["image"].tolist()
    assert "3_left.jpg" not in df_6["image"].tolist()
    assert len(df_6) == 6
    ds_6 = ODIRDataset(df_6, image_dir=proc_dir)
    _, y_6 = ds_6[0]
    assert y_6.shape == (6,)


def test_get_transforms_train_augment_false_deterministic(monkeypatch):
    """Verify get_transforms('train', augment=False) is 100% deterministic and matches val."""
    from types import SimpleNamespace
    import torch
    import eyevit5.data.transforms as tf_mod

    mean = [0.5, 0.5, 0.5]
    std = [0.2, 0.2, 0.2]

    # Non-uniform asymmetric RGB image so rotation, flip, or color jitter produces clear changes
    yy, xx = np.meshgrid(np.linspace(0, 255, 48), np.linspace(0, 180, 48), indexing="ij")
    img = np.stack([yy, xx, np.roll(yy, 12, axis=1)], axis=-1).astype(np.uint8)
    img[:20, :15, 0] = 250
    img[30:, 25:, 2] = 15

    tf_train_no_aug = tf_mod.get_transforms("train", mean=mean, std=std, img_size=32, augment=False)
    tf_val = tf_mod.get_transforms("val", mean=mean, std=std, img_size=32)

    out_val = tf_val(img)
    assert out_val.shape == (3, 32, 32)
    for _ in range(8):
        out_no_aug = tf_train_no_aug(img)
        assert out_no_aug.shape == (3, 32, 32)
        assert torch.equal(out_no_aug, out_val)

    tf_train_aug = tf_mod.get_transforms("train", mean=mean, std=std, img_size=32)
    aug_outs = [tf_train_aug(img) for _ in range(10)]
    assert any(not torch.equal(aug_outs[0], o) for o in aug_outs[1:])

    # Also verify the torchvision.transforms pipeline assembly branch explicitly
    class _DummyOp:
        def __init__(self, name):
            self.name = name

    dummy_tv = SimpleNamespace(
        InterpolationMode=SimpleNamespace(BICUBIC="BICUBIC"),
        Compose=lambda ops: ops,
        Normalize=lambda mean, std: _DummyOp("Normalize"),
        ToPILImage=lambda: _DummyOp("ToPILImage"),
        Resize=lambda size, interpolation=None: _DummyOp("Resize"),
        RandomRotation=lambda degrees: _DummyOp("RandomRotation"),
        RandomHorizontalFlip=lambda p: _DummyOp("RandomHorizontalFlip"),
        ColorJitter=lambda brightness, contrast: _DummyOp("ColorJitter"),
        ToTensor=lambda: _DummyOp("ToTensor"),
    )
    monkeypatch.setattr(tf_mod, "transforms", dummy_tv)

    ops_no_aug = [op.name for op in tf_mod.get_transforms("train", mean=mean, std=std, img_size=32, augment=False)]
    assert ops_no_aug == ["ToPILImage", "Resize", "ToTensor", "Normalize"]

    ops_aug = [op.name for op in tf_mod.get_transforms("train", mean=mean, std=std, img_size=32, augment=True)]
    assert ops_aug == [
        "ToPILImage",
        "Resize",
        "RandomRotation",
        "RandomHorizontalFlip",
        "ColorJitter",
        "ToTensor",
        "Normalize",
    ]
