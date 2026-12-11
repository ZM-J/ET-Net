# Dataset Download and Cleaning Guide

This project uses `scripts/prepare_datasets.py` to download, validate, clean, and standardize retinal vessel segmentation datasets into a unified directory layout, including automatic edge-map generation (`edges/`).

## Standardized Directory Layout

After preparation, every dataset follows the exact same structure:

```text
data/processed/
└── <DATASET>/                  # DRIVE or CHASEDB1
    ├── train/
    │   ├── images/*.png        # RGB fundus images
    │   ├── labels/*.png        # Binary vessel ground truth (0 / 255)
    │   ├── edges/*.png         # Generated 1-pixel binary edge maps (0 / 255)
    │   └── masks/*.png         # Field-of-view (FOV) masks (0 / 255)
    ├── val/
    │   └── ...
    └── test/
        └── ...
```

## 1. CHASE-DB1

CHASE-DB1 contains 28 retinal images (14 subjects, left `L` and right `R` eyes). Following standard evaluation practice:
- `train`: `01L` – `10R` (20 images)
- `val` / `test`: `11L` – `14R` (8 images)

### Automatic Download and Cleaning

```bash
uv run scripts/prepare_datasets.py --dataset CHASEDB1 --download
```

If you already have a local archive, pass `--archive`:

```bash
uv run scripts/prepare_datasets.py --dataset CHASEDB1 --archive path/to/CHASEDB1.zip
```

## 2. DRIVE

The official DRIVE dataset is hosted on Grand Challenge and requires free registration before downloading: [https://drive.grand-challenge.org/](https://drive.grand-challenge.org/).

- The official training set has 20 images (`21` – `40`). By default, `21` – `36` (16 images) are assigned to `train` and `37` – `40` (4 images) to `val`.
- The official test set has 20 images (`01` – `20`), assigned to `test`.

### Cleaning Commands

```bash
# Option A: Prepare directly from a local zip/tar archive
uv run scripts/prepare_datasets.py --dataset DRIVE --archive path/to/DRIVE.zip

# Option B: Place extracted training/ and test/ folders under data/raw/DRIVE/ and run
uv run scripts/prepare_datasets.py --dataset DRIVE
```

## 3. Montgomery County (MC) & LUNA (2D Lung CT)

### MC (Chest X-Ray)

```bash
uv run scripts/prepare_datasets.py --dataset MC --download
```

### LUNA (2D Lung CT on Kaggle)

LUNA (`kmader/finding-lungs-in-ct-data`) is hosted on Kaggle and requires a Kaggle API token (passed via `KAGGLE_API_TOKEN` or `--kaggle-token`, never committed to the repository):

```powershell
# Option A: Prepare LUNA directly with your Kaggle token
$env:KAGGLE_API_TOKEN = "your_kaggle_token"
uv run scripts/prepare_datasets.py --dataset LUNA --download

# Option B: Generic Kaggle dataset downloader script
uv run scripts/download_kaggle.py --dataset kmader/finding-lungs-in-ct-data --out data/raw/LUNA --paths 2d_images.zip 2d_masks.zip
```

## What `prepare_datasets.py` Does

1. **Format Standardization**: Converts `.tif`, `.jpg`, and `.gif` files into lossless `.png`.
2. **Dimension & Alignment Validation**: Verifies that every image, ground-truth label, and FOV mask share identical dimensions and raises an error on missing pairs.
3. **Strict Binarization**: Converts labels and masks via grayscale thresholding (`> 127`) into strict `{0, 255}` `uint8` PNGs, eliminating the `PIL.Image.convert('1')` boolean-division bug in modern Pillow/NumPy.
4. **Edge Map Generation**: Computes central finite-difference gradients ($\sqrt{g_x^2 + g_y^2} > 0$) on binary vessel labels to produce edge-attention ground truth.
