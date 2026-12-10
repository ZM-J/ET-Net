# Experiment Reproduction Guide

This guide describes how to reproduce ET-Net training and evaluation on **DRIVE** and **CHASE-DB1** using this **non-official** PyTorch implementation.

## Default Hardware & Hyperparameters

The default configs ([configs/drive.yaml](../configs/drive.yaml) and [configs/chasedb1.yaml](../configs/chasedb1.yaml)) follow the **MICCAI 2019 paper** settings while fitting comfortably on a 12 GB GPU (such as an NVIDIA RTX 3060):
- **Backbone**: ImageNet-pretrained ResNet-50 with E-Block 4 dilation (`output_stride_16: true`)
- **Training Crop Size**: `512 x 512`
- **Effective Batch Size**: `16` (`batch_size: 4` × `grad_accum_steps: 4`, with `amp: true`)
- **Optimizer**: Adam (`lr = 5e-3`, `weight_decay = 5e-4`)
- **LR Schedule**: Polynomial decay (`power = 0.9`) over `300` epochs
- **Loss Function**: $\mathcal{L} = \alpha \mathcal{L}_{\text{seg}} + (1 - \alpha)\mathcal{L}_{\text{edge}}$ with $\alpha = 0.3$, computing Lovász-Softmax in `float32`
- **Data Augmentation**: Random mirror, random scale (`0.5 ~ 2.0`), random rotation (`-10° ~ 10°`), and random color jitter (`p = 0.5`)
- **Inference**: Sliding-window overlap averaging (`crop_size = 512`, `stride_size = 64`)

> Measured on **NVIDIA GeForce RTX 3060 (12 GB)** with `512 x 512` input, `batch_size: 4`, `grad_accum_steps: 4`, and `amp: true`: **Peak VRAM = 2151.6 MB (~2.10 GB)**.
> If you want even lower VRAM usage, pass `--batch-size 2 --grad-accum-steps 8 --grad-checkpoint` to `train.py`.

## Step-by-Step Reproduction

### Step 1: Prepare Datasets

```bash
uv run scripts/prepare_datasets.py --dataset CHASEDB1 --download
uv run scripts/prepare_datasets.py --dataset DRIVE --archive path/to/DRIVE.zip
```

### Step 2: Train ET-Net

```bash
# DRIVE
uv run train.py --config configs/drive.yaml --name drive_repro

# CHASE-DB1
uv run train.py --config configs/chasedb1.yaml --name chasedb1_repro
```

Monitor loss, learning rate, and validation metrics in TensorBoard:

```bash
uv run tensorboard --logdir outputs/
```

### Step 3: Evaluate with Sliding-Window Inference

```bash
uv run eval.py --config configs/drive.yaml --checkpoint outputs/drive_repro/checkpoints/best.pth --split val
uv run eval.py --config configs/chasedb1.yaml --checkpoint outputs/chasedb1_repro/checkpoints/best.pth --split test
```

Evaluation results are printed to the console and saved to:
- `outputs/<name>/eval_<split>/eval_metrics.json`
- `outputs/<name>/eval_<split>/roc_curve.png`

### Step 4: Generate Segmentation Predictions and Visuals

```bash
uv run predict.py --config configs/drive.yaml --checkpoint outputs/drive_repro/checkpoints/best.pth --split test
```
