# ET-Net: A Generic Edge-aTtention Guidance Network for Medical Image Segmentation

[![Python](https://img.shields.io/badge/Python-3.11%20~%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.6-ee4c2c.svg)](https://pytorch.org/)
[![uv](https://img.shields.io/badge/env-uv-purple.svg)](https://docs.astral.sh/uv/)

A **non-official** PyTorch GPU implementation and reproducible refactoring of the MICCAI 2019 paper **ET-Net: A Generic Edge-aTtention Guidance Network for Medical Image Segmentation**.

> **Disclaimer:** This repository is a **non-official** (unofficial) community reproduction of ET-Net, not affiliated with the original authors. It follows the paper's architecture (ResNet-50 with output stride 1/16, EGM, WAM, Lovász-Softmax combined loss, `512x512` crops, and effective batch size 16 via gradient accumulation + AMP).

---

## Repository Structure

```text
ET-Net/
├── pyproject.toml              # uv dependencies and PyTorch CUDA index configuration
├── configs/
│   ├── drive.yaml              # Experiment configuration for DRIVE
│   ├── chasedb1.yaml           # Experiment configuration for CHASE-DB1
│   ├── mc.yaml                 # Experiment configuration for Montgomery County (MC)
│   ├── luna.yaml               # Experiment configuration for LUNA 2D Lung CT
│   ├── drishti_gs.yaml         # Experiment configuration for Drishti-GS (3-class OD/OC)
│   └── refuge.yaml             # Experiment configuration for REFUGE (3-class OD/OC)
├── scripts/
│   ├── prepare_datasets.py     # Dataset download, cleaning, splitting, and edge map generation
│   ├── download_kaggle.py      # Generic Kaggle dataset downloader (uses KAGGLE_API_TOKEN)
│   └── export_release.py       # Export lightweight release weights with SHA-256 checksum
├── src/etnet/
│   ├── config.py               # YAML configuration dataclasses and loader
│   ├── models/                 # Encoder / Decoder / EGM / WAM / ETNet
│   ├── data/                   # Unified dataset loader and augmentations
│   ├── losses/                 # Lovasz-Softmax loss (AMP float32-safe)
│   ├── engine/                 # Training, sliding-window evaluation, and inference engines
│   └── utils/                  # Seed helper, sliding-window tiling, metrics, and ROC plotting
├── docs/
│   ├── datasets.md             # Dataset download and cleaning guide
│   ├── reproduction.md         # Step-by-step reproduction guide
│   └── release_weights.md      # Guide for publishing weights to GitHub Releases
├── train.py                    # Training CLI entrypoint
├── eval.py                     # Evaluation CLI entrypoint
├── predict.py                  # Inference and visualization CLI entrypoint
└── tests/                      # Unit and GPU end-to-end smoke tests
```

---

## 1. Environment Setup (`uv` + PyTorch GPU)

This project uses [`uv`](https://docs.astral.sh/uv/) to manage dependencies and CUDA-enabled PyTorch wheels (configured via `pytorch-cu126` in `pyproject.toml`):

```bash
# 1. Clone the repository
git clone git@github.com:ZM-J/ET-Net.git
cd ET-Net

# 2. Create .venv and install all dependencies (including CUDA PyTorch)
uv sync

# 3. Verify GPU availability
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 2. Dataset Download and Cleaning

See [docs/datasets.md](docs/datasets.md) for full details.

```bash
# Automatically download and clean DRIVE, CHASE-DB1, and MC
uv run scripts/prepare_datasets.py --dataset DRIVE --download
uv run scripts/prepare_datasets.py --dataset CHASEDB1 --download
uv run scripts/prepare_datasets.py --dataset MC --download

# Clean LUNA 2D Lung CT from a local Kaggle archive
uv run scripts/prepare_datasets.py --dataset LUNA --archive path/to/finding-lungs-in-ct-data.zip
```

Cleaned datasets are stored under `data/processed/<DATASET>/{train,val,test}/{images,labels,edges,masks}/` as standardized lossless PNG files with verified spatial alignment and binary masks.

---

## 3. Training, Evaluation, and Inference

### Training

```bash
# Train on DRIVE
uv run train.py --config configs/drive.yaml

# Train on CHASE-DB1
uv run train.py --config configs/chasedb1.yaml

# Resume from a checkpoint
uv run train.py --config configs/drive.yaml --resume outputs/etnet_drive/checkpoints/last.pth
```

All experiment artifacts are saved under `outputs/<experiment_name>/`:
- `config.yaml`: Snapshot of the exact experiment configuration
- `checkpoints/`: `best.pth`, `last.pth`, and periodic `epoch_xxx.pth`
- `metrics.csv`: Validation metrics recorded at each evaluation step
- `tb_logs/`: TensorBoard logs (`uv run tensorboard --logdir outputs/`)

### Evaluation (Full-Image Sliding Window)

```bash
uv run eval.py --config configs/drive.yaml --checkpoint outputs/etnet_drive/checkpoints/best.pth --split val
```

This reports `AUC`, `Accuracy`, `Sensitivity`, `Specificity`, `Dice`, `IoU (fg)`, and `mIoU`, and saves `roc_curve.png` and `eval_metrics.json` under `outputs/<experiment_name>/eval_<split>/`.

### Inference and Visualization

```bash
uv run predict.py --config configs/drive.yaml --checkpoint outputs/etnet_drive/checkpoints/best.pth --split test
```

Outputs are saved to `outputs/<experiment_name>/predictions_<split>/`, including probability maps (`prob/`), binary masks (`binary/`), and 4-panel comparison figures (`visuals/`).

---

## 4. Results & Hardware Benchmark

### Segmentation Results (Binary Tasks: Vessel & Lung)

| Dataset | Paper Acc. (%) | Paper mIoU (%) | Reproduced AUC (%) | Reproduced Acc. (%) | Reproduced mIoU (%) | Reproduced Dice (%) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| DRIVE (`val`, 20/20) | 95.60 | 77.44 | 96.56 | 95.90 | 78.98 | 76.81 |
| CHASE-DB1 (`test`, 14/14) | - | - | 97.17 | 97.02 | 80.13 | 77.61 |
| MC (`test`, 30/22 mirror) | 98.65 | 94.20 | 99.69 | 98.86 | 96.83 | 97.50 |
| LUNA (`test`, 214/53) | 98.68 | 96.23 | 97.92 | 98.11 | 94.90 | 95.97 |

### Optic Disc & Cup Segmentation (3-Class: Table 1)

| Dataset | Paper Dice_OC (%) | Paper Dice_OD (%) | Paper mIoU (%) | Reproduced Dice_OC (%) | Reproduced Dice_OD (%) | Reproduced mIoU (%) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Drishti-GS (`test`, 21/9 HF mirror) | 93.14 | 97.52 | 87.92 | 79.30 | 93.45 | 78.54 |
| REFUGE (`test`, 400/400, BN-adapted*) | 89.12 | 95.29 | 86.70 | 67.94 | 84.59 | 68.01 |

> All reproduced metrics were evaluated using full-image sliding-window inference (`512×512`, `stride=64`) on `best.pth` after 300 epochs of training on an NVIDIA GeForce RTX 3060 (12 GB). Note: the Hugging Face MC mirror provides 52 labeled images (split `30/22` proportionally to `80/58`), and the Hugging Face Drishti-GS mirror provides 30 labeled images (split `21/9`).
>
> \*REFUGE requires manual download from Grand Challenge (`https://refuge.grand-challenge.org/Download/`); see [docs/datasets.md](docs/datasets.md) for the official links, extraction codes, and SHA-256 checksums. REFUGE exhibits a strong cross-camera domain shift between `Training400` (Zeiss Visucam 500, RGB mean `≈ [84, 50, 32]`) and `Validation400`/`Test400` (Canon CR-2, RGB mean `≈ [166, 118, 97]`). Without target-domain adaptation, frozen BN stats on `last.pth` yield `Dice_OC=34.89% / Dice_OD=18.89% / mIoU=24.91%`; with label-free Test-Time BN adaptation on the 400 test images, `last.pth` reaches `Acc=96.62% / Dice_OC=67.94% / Dice_OD=84.59% / mIoU=68.01%`.

### Measured Peak VRAM (NVIDIA GeForce RTX 3060 12 GB)

| Config | Input Size | Micro Batch / Accum | Effective Batch | AMP | Peak VRAM |
| --- | :---: | :---: | :---: | :---: | :---: |
| Paper-faithful (`output_stride_16=true`) | `512×512` | `4 × 4` | `16` | Enabled | **2151.6 MB (~2.10 GB)** |

---

## 5. Testing

```bash
uv run pytest
```

---

## 6. Publishing Weights to GitHub Releases

Use `scripts/export_release.py` to strip optimizer states and generate SHA-256 checksums. See [docs/release_weights.md](docs/release_weights.md) for full instructions.
