# Klasifikasi Gigi — CNN Multi-Label (PyTorch)

Klasifikasi citra kondisi gigi multi-label menggunakan Convolutional Neural Network (CNN) yang dibangun dari awal (*custom CNN*) dengan PyTorch. Model mengklasifikasikan setiap citra ke dalam **8 label kondisi gigi** yang dapat muncul bersamaan pada satu gambar.

## Label (8 kelas, multi-label)

`CALCULUS`, `Cavity`, `Fillings`, `Impacted Tooth`, `Implant`, `caries`, `decay`, `infected-teeth`

## Arsitektur Model — DentalCNNLite

- 4 blok konvolusi: 16 → 32 → 64 → 128 filter (Conv2d + BatchNorm + ReLU + MaxPool)
- Global Average Pooling
- Dropout (0.3 / 0.15)
- Fully-connected: 128 → 64 → 8 output (logits)
- Total parameter: **106.456**
- Loss: `BCEWithLogitsLoss` (multi-hot target), Optimizer: `AdamW` (lr=1e-3, weight_decay=1e-4), Scheduler: `StepLR` (step_size=3, gamma=0.5)
- Input: citra RGB 128×128, ternormalisasi mean/std 0.5

## Dataset

**Atribusi:** Dataset *dental_project* — class-qyovf on [Roboflow Universe](https://universe.roboflow.com/class-qyovf/dental_project-jk2wo), lisensi **CC BY 4.0**.

- Sumber: ekspor Roboflow, format multi-class classification, citra di-resize 640×640 oleh Roboflow
- `datasets/train/` — 6.703 citra
- `datasets/valid/` — 1.845 citra
- `datasets/test/` — 1.229 citra (test set independen)
- Anotasi: `_classes.csv` per split (kolom `filename` + 8 label biner)
- Train + valid digabung menjadi pool **8.548 citra** untuk K-Fold

## Metode Training

**4-Fold Cross Validation** (`KFold`, shuffle, random_state=42) pada pool train+valid, **5 epoch per fold**, batch size 32, evaluasi dengan macro F1 (threshold sigmoid 0.5). Model terbaik dipilih berdasarkan **macro F1 validasi tertinggi**.

### Hasil Validasi per Fold (Macro F1)

| Fold | F1 per epoch | Terbaik |
|---|---|---|
| 1 | 0.5180 → 0.4393 → 0.6205 → 0.6127 → 0.5785 | 0.6205 |
| 2 | 0.4383 → 0.5686 → 0.5343 → 0.6367 → 0.6004 | 0.6367 |
| 3 | 0.3233 → 0.5635 → 0.6483 → 0.5994 → **0.6648** | **0.6648** |
| 4 | 0.4951 → 0.4339 → 0.6156 → 0.6438 → 0.6365 | 0.6438 |

**Best overall: Val Macro F1 = 0.6648 (Fold 3, epoch 5)** — bobot inilah yang dievaluasi pada test set.

### Hasil Test Set Independen (1.229 citra)

| Metrik | Nilai |
|---|---|
| Exact Match Accuracy | 33.28% |
| Hamming Loss | 0.1065 |
| **Macro F1** | **0.6384** |
| Macro Precision | 0.7372 |
| Macro Recall | 0.6238 |
| Micro F1 | 0.6238 |

F1 per label: `infected-teeth` 1.0000 · `Fillings` 0.9091 · `Implant` 0.7010 · `CALCULUS` 0.6923 · `Cavity` 0.5283 · `decay` 0.4599 · `Impacted Tooth` 0.4299 · `caries` 0.3863

## Struktur Folder

```
klasifikasi-gigi-cnn/
├── klasifikasi_gigi_cnn_final.ipynb   # Notebook utama (semua output training tercatat)
├── datasets/                          # Dataset Roboflow (CC BY 4.0)
│   ├── train/  valid/  test/          # citra JPG + _classes.csv
│   └── README.dataset.txt, README.roboflow.txt
├── saved_models/
│   ├── dental_cnn_model.pth           # Bobot model terbaik (Fold 3)
│   └── dental_model_metadata.json     # Metadata: kelas, threshold, metrik test
├── confusion_matrix_gigi.png          # Confusion matrix 8 label pada test set
└── requirements.txt
```

## Cara Instalasi & Menjalankan

```bash
# 1. Install dependensi (Python 3.12 teruji)
pip install -r requirements.txt

# 2. Jalankan notebook
jupyter notebook klasifikasi_gigi_cnn_final.ipynb
# atau: jupyter lab klasifikasi_gigi_cnn_final.ipynb
```

Notebook berjalan pada **CPU** — tidak memerlukan GPU. Eksekusi seluruh notebook (termasuk training 4-Fold) memakan waktu sekitar ±100 menit pada CPU.

### Load model untuk inferensi

```python
import torch
checkpoint = torch.load("saved_models/dental_cnn_model.pth", map_location="cpu", weights_only=False)
class_names = checkpoint["class_names"]          # 8 label
threshold = checkpoint["threshold"]              # 0.5
# bangun DentalCNNLite (lihat cell Langkah 6 di notebook), lalu:
# model.load_state_dict(checkpoint["model_state_dict"])
# probs = torch.sigmoid(model(x)) ; pred = probs >= threshold
```

## Catatan

- Model ini adalah hasil penelitian/edukasi, **bukan alat diagnosis medis**.
- Citra dataset bersumber dari Roboflow (CC BY 4.0) — lihat atribusi di atas.
