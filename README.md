# Klasifikasi Penyakit Mata pada Citra Fundus Menggunakan Arsitektur ViT-5 dan Explainable Artificial Intelligence

Implementasi kode penelitian Tugas Akhir oleh **Bimantara Ardi Winata** (NIM: 103012300282, Program Studi Sarjana Informatika, Telkom University).

Proyek ini melakukan fine-tuning arsitektur **ViT-5 Small** (ImageNet-1k pre-trained, 224×224, ±22M parameter) pada skenario **monokular (1 mata / *per-eye*)** menggunakan dataset resmi **OIA-ODIR** (10.000 citra dari 5.000 pasien), serta mengintegrasikan Explainable AI (**Attention × Gradient**, Persamaan 3.6 proposal) untuk visualisasi area lesi patologis retina.

---

## ⚠️ Disclaimer Medis
> **PENTING**: Kode dan model dalam repositori ini dibangun murni untuk keperluan penelitian akademik tugas akhir. Model ini **TIDAK** ditujukan atau disertifikasi sebagai perangkat diagnosis klinis langsung pada pasien. Keputusan medis tetap merupakan kewenangan penuh tenaga medis/dokter spesialis mata yang kompeten.

---

## 1. Ringkasan Arsitektur & 5 Konfigurasi Eksperimen Seri V4

- **Backbone**: ViT-5 Small (`patch_size=16, embed_dim=384, depth=12, num_heads=6, RMSNorm, RoPE, QK-Norm, flash=False`)
- **Dataset & Pembagian Resmi OIA-ODIR**:
  - `Training Set` $\rightarrow$ `train` (*norm stats*, *resampling* khusus varian terkait, dan pelatihan)
  - `Off-site Test Set` $\rightarrow$ `val` (*early stopping* & *threshold tuning*, tanpa augmentasi/resampling)
  - `On-site Test Set` $\rightarrow$ `test` (evaluasi akhir satu kali)
- **Hyperparameter Kontrol Seragam**: `AdamW` ($lr = 5 \times 10^{-5}$, $weight\_decay = 0.003$), `CosineAnnealingLR`, `batch_size = 16`, `dropout = 0.3`, `drop_path = 0.05`, **`pos_weight_mode: sqrt`**, `epochs: 15–50`, `early_stopping: patience 8` pada **`val_macro_f1`**, **Single Seed `42`**.
- **5 Skenario Eksperimen Seri V4**:

| Varian | Deskripsi Skenario | Notebook Colab | Config YAML | Kelas Aktif | `pos_weight_mode` | Resampling (`train`) |
|---|---|---|---|---|---|---|
| **V4** | Baseline (Dengan Augmentasi, Tanpa Resampling, `sqrt`) | [`run_on_colabV4.ipynb`](run_on_colabV4.ipynb) | [`configs/v4.yaml`](configs/v4.yaml) | 8 (`N, D, G, C, A, H, M, O`) | `sqrt` | Tidak ada (Augmentasi `train` aktif) |
| **V4.1** | Tanpa Augmentasi & Tanpa Resampling (`sqrt`) | [`run_on_colab_v4_1.ipynb`](run_on_colab_v4_1.ipynb) | [`configs/v4_1_no_aug_no_resampling.yaml`](configs/v4_1_no_aug_no_resampling.yaml) | 8 (`N, D, G, C, A, H, M, O`) | `sqrt` | Tidak ada (`train_augmentation: false`) |
| **V4.2** | Hapus Kelas `H` (`sqrt`, 7 Kelas) | [`run_on_colab_v4_2.ipynb`](run_on_colab_v4_2.ipynb) | [`configs/v4_2_no_h.yaml`](configs/v4_2_no_h.yaml) | 7 (`N, D, G, C, A, M, O`) | `sqrt` | Tidak ada |
| **V4.3** | Hapus Kelas `H` & `O` (`sqrt`, 6 Kelas) | [`run_on_colab_v4_3.ipynb`](run_on_colab_v4_3.ipynb) | [`configs/v4_3_no_h_o.yaml`](configs/v4_3_no_h_o.yaml) | 6 (`N, D, G, C, A, M`) | `sqrt` | Tidak ada |
| **V4.5** | Dengan Augmentasi & Dengan Resampling (`sqrt`) | [`run_on_colab_v4_5.ipynb`](run_on_colab_v4_5.ipynb) | [`configs/v4_5_aug_resampled.yaml`](configs/v4_5_aug_resampled.yaml) | 8 (`N, D, G, C, A, H, M, O`) | `sqrt` | Undersample `N: 0.75`, Oversample `H:4, M/A/G/C:2` (`train_augmentation: true`) |

- **Metrik Evaluasi Utama**: **Macro F1-Score (utama)**, **Micro F1-Score**, **Macro AUC-ROC**, dan **Cohen's Kappa** (one-vs-rest per kelas lalu dirata-ratakan secara makro).
- **xAI**: Attention × Gradient ($R_c = \text{ReLU}(A \odot \frac{\partial s_c}{\partial A})$) dengan opsi agregasi Layer Rollout atau Last Block pada grid $14 \times 14$.

---

## 2. Struktur Repositori

```text
.
├── README.md                        # Dokumentasi & panduan reproduksi
├── requirements.txt                 # Daftar dependensi Python
├── run_on_colabV4.ipynb                 # Notebook V4 (Baseline sqrt 8 Kelas)
├── run_on_colab_v4_1.ipynb              # Notebook V4.1 (Tanpa Augmentasi & Tanpa Resampling)
├── run_on_colab_v4_2.ipynb              # Notebook V4.2 (7 Kelas tanpa H, sqrt)
├── run_on_colab_v4_3.ipynb              # Notebook V4.3 (6 Kelas tanpa H & O, sqrt)
├── run_on_colab_v4_5.ipynb              # Notebook V4.5 (Dengan Augmentasi & Resampling)
├── configs/
│   ├── v4.yaml                          # Konfigurasi V4 Baseline (sqrt, 8 Kelas)
│   ├── v4_1_no_aug_no_resampling.yaml   # Konfigurasi V4.1 (tanpa augmentasi & tanpa resampling)
│   ├── v4_2_no_h.yaml                   # Konfigurasi V4.2 (7 kelas tanpa H, sqrt)
│   ├── v4_3_no_h_o.yaml                 # Konfigurasi V4.3 (6 kelas tanpa H & O, sqrt)
│   ├── v4_5_aug_resampled.yaml          # Konfigurasi V4.5 (dengan augmentasi & resampling)
│   └── literature_baselines.yaml    # Angka pembanding Tabel 2.2 & OIA-ODIR
├── third_party/ViT-5/               # Clone resmi repo ViT-5
├── splits/                          # Hasil pembagian dataset OIA-ODIR
├── artifacts/                       # Cache norm stats & tuned thresholds
├── src/eyevit5/
│   ├── constants.py                 # Konstanta dimensi & urutan label
│   ├── data/                        # Parsing label, FOV crop, split, transforms, dataset
│   ├── models/                      # ViT-5 loader & classifier head
│   ├── train/                       # Class-weighted loss, optimizer & training engine
│   ├── eval/                        # Metrik evaluasi utama & diagnostik, threshold tuning
│   └── xai/                         # Attention x Gradient extraction & visualization
├── scripts/
│   ├── prepare_data.py              # FOV crop & resize ke 224x224
│   ├── make_splits.py               # Split OIA-ODIR & hitung norm stats train
│   ├── train.py                     # Pelatihan model ViT-5 Small monokular
│   ├── evaluate.py                  # Evaluasi model pada val / test set
│   ├── explain.py                   # Visualisasi heatmap xAI 3-kolom
│   └── compare_literature.py        # Pembuatan tabel perbandingan literatur
├── tests/                           # Unit testing (pytest)
└── results/                         # Metrik, grafik ROC, matriks konfusi & xAI heatmaps
```

---

## 3. Menjalankan di Google Colab (Direkomendasikan)

1. Pilih salah satu dari 5 notebook Seri V4 sesuai skenario yang diinginkan (misalnya [`run_on_colabV4.ipynb`](run_on_colabV4.ipynb) untuk baseline `sqrt`, [`run_on_colab_v4_1.ipynb`](run_on_colab_v4_1.ipynb) untuk tanpa augmentasi & tanpa resampling, atau [`run_on_colab_v4_5.ipynb`](run_on_colab_v4_5.ipynb) untuk dengan augmentasi & resampling).
2. Pastikan Runtime Google Colab diatur ke **GPU** (*Runtime* -> *Change runtime type* -> *T4 GPU*).
3. Siapkan `OIA-ODIR.zip` (atau folder dataset OIA-ODIR / cache `processed_oia_odir_224.zip`) di Google Drive, lalu jalankan sel notebook secara berurutan dari atas ke bawah.

---

## 4. Eksekusi Mandiri via Terminal / CLI

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prapemrosesan citra FOV crop & resize 224x224
python scripts/prepare_data.py --raw /content/data/raw_oia_odir --out data/processed/224

# 3. Pembuatan split monokular resmi OIA-ODIR & norm stats train
python scripts/make_splits.py --raw /content/data/raw_oia_odir --processed-dir data/processed/224 --out splits/split_oia_odir_8class.csv

# 4. Smoke test (opsional) & pelatihan penuh (ganti config sesuai varian V4–V4.5)
python scripts/train.py --config configs/v4.yaml --smoke
python scripts/train.py --config configs/v4.yaml

# 5. Evaluasi Off-site (val) & On-site (test)
python scripts/evaluate.py --config configs/v4.yaml --ckpt checkpoints/best.pt --split val
python scripts/evaluate.py --config configs/v4.yaml --ckpt checkpoints/best.pt --split test

# 6. Visualisasi Explainable AI (xAI) & Perbandingan Literatur
python scripts/explain.py --config configs/v4.yaml --ckpt checkpoints/best.pt --split test --n-per-class 4 --agg rollout
python scripts/compare_literature.py --metrics results/test_metrics.json --val-metrics results/val_metrics.json

# 7. Unit Test
pytest -q
```
