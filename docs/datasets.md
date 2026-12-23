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

## 4. REFUGE (3-Class Optic Disc & Cup)

REFUGE is hosted on Grand Challenge and Baidu Pan and requires manual download (no automatic download is provided):
- Official portal: [https://ichallenges.grand-challenge.org/Home/](https://ichallenges.grand-challenge.org/Home/)
- Download page: [https://refuge.grand-challenge.org/Download/](https://refuge.grand-challenge.org/Download/)

| Split | Content | Archive | Baidu Pan Link | PWD | SHA-256 |
| --- | --- | --- | --- | :---: | --- |
| Train | Images & Glaucoma labels | `REFUGE-Training400.zip` | [pan.baidu.com/s/1NXs730GvJQzhuHe_RupRfw](https://pan.baidu.com/s/1NXs730GvJQzhuHe_RupRfw) | `lvdd` | `C6D4F8CD66B0B558F8F63245803CBA53E774AB6C5DE9DFB7BD113A6E30FB183A` |
| Train | Disc/cup/fovea annotations | `Annotation-Training400.zip` | [pan.baidu.com/s/17I_TjUskYoi2jhXpXXGvUg](https://pan.baidu.com/s/17I_TjUskYoi2jhXpXXGvUg) | `ptc3` | `05ED8DAC660236C78E723FB47B0E6B604DC869553EFFEADADBC9330AE9155CF2` |
| Val | Images | `REFUGE-Validation400.zip` | [pan.baidu.com/s/1GGoFKRvdR5r9WkE0pw1Plw](https://pan.baidu.com/s/1GGoFKRvdR5r9WkE0pw1Plw) | `spnu` | `B4C51D51990FA2247A393D201518180F2FF89F21CE197BEF8889EF72574593DA` |
| Val | Disc/cup/fovea & Glaucoma GT | `REFUGE-Validation400-GT.zip` | [pan.baidu.com/s/196Twsts7s25Fdbmh0wEV0Q](https://pan.baidu.com/s/196Twsts7s25Fdbmh0wEV0Q) | `tzmg` | `01BEBA7661CA21FF04BA1B7AAADEC0930D766773DEBF7AD4268E66954108920E` |
| Test | Images | `REFUGE-Test400.zip` | [pan.baidu.com/s/1I626Bdy4Iy5_dlrFkWjutA](https://pan.baidu.com/s/1I626Bdy4Iy5_dlrFkWjutA) | `k49i` | `FF8A2F14EC94812186310CBF490A69C6DEED9D9377C1F9DD5BA05EE0FF1A99CB` |
| Test | Disc/cup/fovea & Glaucoma GT | `REFUGE-Test-GT.zip` | [pan.baidu.com/s/1qU6HfiAayC88rnMrR3YXZQ](https://pan.baidu.com/s/1qU6HfiAayC88rnMrR3YXZQ) | `frol` | `A67BF8B17DC9D3225C52791531C900AA38E9D84300FB7FED468E3FCD20939B23` |

### Cleaning Command

After downloading all 6 zip files to `<REFUGE_DIR>` (or `data/raw/REFUGE/`):

```bash
python scripts/prepare_datasets.py --dataset REFUGE --refuge-dir <REFUGE_DIR> --verify-sha256
```

`prepare_datasets.py` automatically:
1. Skips macOS metadata entries (`__MACOSX/`, `._*`, `.DS_Store`).
2. Converts raw BMP masks (`255`: background, `128`: optic disc ring, `0`: optic cup) into 3-class IDs (`0`: background, `1`: optic disc ring, `2`: optic cup).
3. Crops a square ROI centered on the optic disc (`1.6x` margin, minimum half-size `256`) and resizes to `512x512`.
4. Generates 1-pixel binary edge maps for both OD and OC boundaries.

## What `prepare_datasets.py` Does

1. **Format Standardization**: Converts `.tif`, `.jpg`, and `.gif` files into lossless `.png`.
2. **Dimension & Alignment Validation**: Verifies that every image, ground-truth label, and FOV mask share identical dimensions and raises an error on missing pairs.
3. **Strict Binarization**: Converts labels and masks via grayscale thresholding (`> 127`) into strict `{0, 255}` `uint8` PNGs, eliminating the `PIL.Image.convert('1')` boolean-division bug in modern Pillow/NumPy.
4. **Edge Map Generation**: Computes central finite-difference gradients ($\sqrt{g_x^2 + g_y^2} > 0$) on binary vessel labels to produce edge-attention ground truth.
