"""Download, clean, split, and generate edge maps for DRIVE and CHASE-DB1.

Examples:
    # Download & prepare both datasets automatically
    uv run scripts/prepare_datasets.py --dataset all --download

    # Prepare from a local zip archive or extracted folder
    uv run scripts/prepare_datasets.py --dataset DRIVE --archive path/to/DRIVE.zip
    uv run scripts/prepare_datasets.py --dataset CHASEDB1 --raw-dir path/to/CHASEDB1
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from tqdm import tqdm

HF_REPOS = {
    "DRIVE": "Zomba/DRIVE-digital-retinal-images-for-vessel-extraction",
    "CHASEDB1": "Zomba/CHASE_DB1-retinal-dataset",
    "MC": "Famatsu123/montgomery-shenzhen-tuberculosis-cxr",
    "DRISHTI_GS": "dennisheraldi/Drishti_GS",
}

MC_URL = "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip"
KAGGLE_LUNA_SLUG = "kmader/finding-lungs-in-ct-data"


def download_kaggle_dataset(slug: str, dest_dir: Path, token: str, paths: list[str] | None = None) -> bool:
    """Download a Kaggle dataset (or specific files) using kagglehub and KAGGLE_API_TOKEN."""
    try:
        import kagglehub
    except ImportError:
        print("[WARN] kagglehub is not installed. Run `uv sync` first.")
        return False

    os.environ["KAGGLE_API_TOKEN"] = token.strip()
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        if paths:
            for subpath in paths:
                cached: Path | None = None
                for attempt in range(1, 6):
                    try:
                        cached = Path(kagglehub.dataset_download(slug, path=subpath))
                        break
                    except Exception as exc:
                        if attempt == 5:
                            raise
                        print(f"[WARN] Attempt {attempt}/5 failed for {subpath} ({exc}), resuming...")
                assert cached is not None
                if cached.is_dir():
                    shutil.copytree(cached, dest_dir / cached.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(cached, dest_dir / cached.name)
        else:
            cached = Path(kagglehub.dataset_download(slug))
            shutil.copytree(cached, dest_dir, dirs_exist_ok=True)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Failed to download Kaggle dataset {slug}: {exc}")
        return False


def download_hf_subpath(repo_id: str, subpath: str, dest_dir: Path) -> bool:
    """Download all files under a specific subpath of a Hugging Face dataset repo."""
    api_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/{subpath}"
    with requests.Session() as session:
        try:
            resp = session.get(api_url, timeout=20)
            resp.raise_for_status()
            items = resp.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"[WARN] Failed to list {api_url}: {exc}")
            return False

        for item in items:
            if item.get("type") != "file":
                continue
            rel_path = item["path"]
            out_path = dest_dir / rel_path
            if out_path.exists() and out_path.stat().st_size == item.get("size", -1):
                continue
            file_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_path}"
            if not download_file(file_url, out_path, session=session):
                return False
    return True


def compute_edge_map(binary_label: np.ndarray) -> np.ndarray:
    """Compute binary 1-pixel edge map from a {0, 1} label array via central differences."""
    img = binary_label.astype(np.float32)
    gx = np.zeros_like(img, dtype=np.float32)
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) * 0.5
    gx[:, -1] = img[:, -1] - img[:, -2]

    gy = np.zeros_like(img, dtype=np.float32)
    gy[0, :] = img[1, :] - img[0, :]
    gy[1:-1, :] = (img[2:, :] - img[:-2, :]) * 0.5
    gy[-1, :] = img[-1, :] - img[-2, :]

    edge = (gx * gx + gy * gy) > 0.0
    return (edge.astype(np.uint8)) * 255


def download_file(
    url: str,
    dest: Path,
    timeout: int = 30,
    retries: int = 3,
    session: requests.Session | None = None,
) -> bool:
    """Download a file with retries and progress bar; return True if successful."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    client = session or requests
    for attempt in range(1, retries + 1):
        try:
            with client.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with dest.open("wb") as f, tqdm(
                    total=total if total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    desc=f"Downloading {dest.name}",
                    leave=False,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 64):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            return True
        except (requests.RequestException, OSError) as exc:
            if dest.exists():
                dest.unlink()
            if attempt == retries:
                print(f"[WARN] Failed to download from {url} after {retries} attempts: {exc}")
                return False
    return False


def download_hf_dataset(repo_id: str, dest_dir: Path) -> bool:
    """Download train/{input,label} and val/{input,label} from a Hugging Face dataset repo."""
    with requests.Session() as session:
        for split in ("train", "val"):
            for sub in ("input", "label"):
                api_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/{split}/{sub}"
                try:
                    resp = session.get(api_url, timeout=20)
                    resp.raise_for_status()
                    items = resp.json()
                except (requests.RequestException, ValueError) as exc:
                    print(f"[WARN] Failed to list {api_url}: {exc}")
                    return False

                for item in items:
                    if item.get("type") != "file":
                        continue
                    rel_path = item["path"]
                    out_path = dest_dir / rel_path
                    if out_path.exists() and out_path.stat().st_size == item.get("size", -1):
                        continue
                    file_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_path}"
                    if not download_file(file_url, out_path, session=session):
                        return False
    return True


def extract_archive(archive_path: Path, extract_to: Path) -> Path:
    """Extract .zip or .tar/.tar.gz archive into extract_to."""
    extract_to.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_to)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_to)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")
    return extract_to


def clean_and_save_sample(
    sample_id: str,
    image_path: Path,
    out_split_dir: Path,
    label_path: Path | None = None,
    mask_path: Path | None = None,
) -> tuple[int, int, float]:
    """Clean image, label, mask, and generate edge map into standardized PNGs."""
    for sub in ("images", "masks"):
        (out_split_dir / sub).mkdir(parents=True, exist_ok=True)
    if label_path is not None:
        (out_split_dir / "labels").mkdir(parents=True, exist_ok=True)
        (out_split_dir / "edges").mkdir(parents=True, exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    img.save(out_split_dir / "images" / f"{sample_id}.png", format="PNG")

    if mask_path is not None and mask_path.exists():
        mask_img = Image.open(mask_path).convert("L")
        if mask_img.size != (w, h):
            raise ValueError(f"Mask size mismatch for {sample_id}: {mask_img.size} vs {(w, h)}")
        mask_bin = (np.array(mask_img, dtype=np.uint8) > 127).astype(np.uint8) * 255
    else:
        mask_bin = np.full((h, w), 255, dtype=np.uint8)
    Image.fromarray(mask_bin).save(out_split_dir / "masks" / f"{sample_id}.png", format="PNG")

    fg_ratio = 0.0
    if label_path is not None:
        lbl_img = Image.open(label_path).convert("L")
        if lbl_img.size != (w, h):
            raise ValueError(f"Label size mismatch for {sample_id}: {lbl_img.size} vs {(w, h)}")
        lbl_bin = (np.array(lbl_img, dtype=np.uint8) > 127).astype(np.uint8)
        fg_ratio = float(lbl_bin.mean())
        Image.fromarray(lbl_bin * 255).save(out_split_dir / "labels" / f"{sample_id}.png", format="PNG")
        edge_bin = compute_edge_map(lbl_bin)
        Image.fromarray(edge_bin).save(out_split_dir / "edges" / f"{sample_id}.png", format="PNG")

    return w, h, fg_ratio


def _find_subdir_containing(root: Path, filename_glob: str) -> Path | None:
    matches = list(root.rglob(filename_glob))
    if not matches:
        return None
    return matches[0].parent


def _prepare_hf_layout(raw_dataset_dir: Path, out_root: Path, dataset_name: str) -> bool:
    """Clean a dataset laid out as {train,val}/{input,label} (from Hugging Face mirror)."""
    required = [
        raw_dataset_dir / split / sub
        for split in ("train", "val")
        for sub in ("input", "label")
    ]
    if not all(p.exists() for p in required):
        return False

    if out_root.exists():
        shutil.rmtree(out_root)

    counts: dict[str, int] = {}
    for split in ("train", "val"):
        in_dir = raw_dataset_dir / split / "input"
        lbl_dir = raw_dataset_dir / split / "label"
        lbl_files = sorted(p for p in lbl_dir.iterdir() if p.is_file())
        lbl_by_stem = {p.stem: p for p in lbl_files}
        images = sorted(p for p in in_dir.iterdir() if p.is_file())
        for img_p in images:
            lbl_p = lbl_by_stem.get(img_p.stem)
            if lbl_p is None:
                lbl_p = next((p for p in lbl_files if p.stem.startswith(f"{img_p.stem}_")), None)
            if lbl_p is None:
                raise FileNotFoundError(f"Missing label for {img_p.name} in {lbl_dir}")
            clean_and_save_sample(
                sample_id=img_p.stem,
                image_path=img_p,
                label_path=lbl_p,
                mask_path=None,
                out_split_dir=out_root / split,
            )
        counts[split] = len(images)

    if (out_root / "val").exists():
        shutil.copytree(out_root / "val", out_root / "test")

    print(
        f"[OK] {dataset_name} prepared at {out_root}: "
        f"train={counts.get('train', 0)}, val={counts.get('val', 0)}, test={counts.get('val', 0)}"
    )
    return True


def prepare_drive(
    raw_dir: Path,
    processed_root: Path,
    archive: Path | None = None,
    url: str | None = None,
    download: bool = False,
    val_count: int = 4,
) -> None:
    """Prepare DRIVE dataset into data/processed/DRIVE/{train,val,test}."""
    drive_raw = raw_dir / "DRIVE"
    if archive is not None:
        extract_archive(archive, drive_raw)
    elif download:
        if url:
            dl_path = raw_dir / "DRIVE_download.zip"
            if download_file(url, dl_path):
                extract_archive(dl_path, drive_raw)
        else:
            download_hf_dataset(HF_REPOS["DRIVE"], drive_raw)

    out_root = processed_root / "DRIVE"
    if drive_raw.exists() and _prepare_hf_layout(drive_raw, out_root, "DRIVE"):
        return

    train_img_dir = _find_subdir_containing(drive_raw, "*_training.tif") if drive_raw.exists() else None
    if train_img_dir is None:
        print(
            "\n[INFO] DRIVE raw files not found.\n"
            "Run with --download, or pass --archive path/to/DRIVE.zip / --raw-dir.\n"
        )
        return

    train_root = train_img_dir.parent
    test_img_dir = _find_subdir_containing(drive_raw, "*_test.tif")
    if out_root.exists():
        shutil.rmtree(out_root)

    train_images = sorted(train_img_dir.glob("*_training.tif"))
    ids = [p.name.split("_")[0] for p in train_images]
    val_ids = set(ids[-val_count:]) if val_count > 0 else set()

    counts = {"train": 0, "val": 0, "test": 0}
    for sid in ids:
        split = "val" if sid in val_ids else "train"
        clean_and_save_sample(
            sample_id=sid,
            image_path=train_root / "images" / f"{sid}_training.tif",
            label_path=train_root / "1st_manual" / f"{sid}_manual1.gif",
            mask_path=train_root / "mask" / f"{sid}_training_mask.gif",
            out_split_dir=out_root / split,
        )
        counts[split] += 1

    if test_img_dir is not None:
        test_root = test_img_dir.parent
        for img_path in sorted(test_img_dir.glob("*_test.tif")):
            sid = img_path.name.split("_")[0]
            lbl_candidate = test_root / "1st_manual" / f"{sid}_manual1.gif"
            clean_and_save_sample(
                sample_id=sid,
                image_path=img_path,
                label_path=lbl_candidate if lbl_candidate.exists() else None,
                mask_path=test_root / "mask" / f"{sid}_test_mask.gif",
                out_split_dir=out_root / "test",
            )
            counts["test"] += 1

    print(
        f"[OK] DRIVE prepared at {out_root}: "
        f"train={counts['train']}, val={counts['val']}, test={counts['test']}"
    )


def prepare_chasedb1(
    raw_dir: Path,
    processed_root: Path,
    archive: Path | None = None,
    url: str | None = None,
    download: bool = False,
    train_subjects: int = 10,
) -> None:
    """Prepare CHASE-DB1 dataset into data/processed/CHASEDB1/{train,val,test}."""
    chase_raw = raw_dir / "CHASEDB1"
    if archive is not None:
        extract_archive(archive, chase_raw)
    elif download:
        if url:
            dl_path = raw_dir / "CHASEDB1.zip"
            if download_file(url, dl_path):
                extract_archive(dl_path, chase_raw)
        else:
            download_hf_dataset(HF_REPOS["CHASEDB1"], chase_raw)

    out_root = processed_root / "CHASEDB1"
    if chase_raw.exists() and _prepare_hf_layout(chase_raw, out_root, "CHASE-DB1"):
        return

    img_dir = _find_subdir_containing(chase_raw, "Image_*.jpg") if chase_raw.exists() else None
    if img_dir is None:
        print(
            "\n[INFO] CHASE-DB1 raw files not found.\n"
            "Run with --download, or pass --archive path/to/CHASEDB1.zip / --raw-dir.\n"
        )
        return

    if out_root.exists():
        shutil.rmtree(out_root)

    train_ids = {f"{n:02d}{side}" for n in range(1, train_subjects + 1) for side in ("L", "R")}
    images = sorted(img_dir.glob("Image_*.jpg"))
    counts = {"train": 0, "val": 0}

    for img_path in images:
        sid = img_path.stem.replace("Image_", "")
        lbl_path = img_dir / f"Image_{sid}_1stHO.png"
        if not lbl_path.exists():
            matches = list(chase_raw.rglob(f"Image_{sid}_1stHO.png"))
            if not matches:
                raise FileNotFoundError(f"Missing 1stHO label for {img_path.name}")
            lbl_path = matches[0]

        split = "train" if sid in train_ids else "val"
        clean_and_save_sample(
            sample_id=sid,
            image_path=img_path,
            label_path=lbl_path,
            mask_path=None,
            out_split_dir=out_root / split,
        )
        counts[split] += 1

    if (out_root / "val").exists():
        shutil.copytree(out_root / "val", out_root / "test")

    print(
        f"[OK] CHASE-DB1 prepared at {out_root}: "
        f"train={counts['train']}, val={counts['val']}, test={counts['val']}"
    )


def prepare_mc(
    raw_dir: Path,
    processed_root: Path,
    archive: Path | None = None,
    url: str | None = None,
    download: bool = False,
    train_count: int = 80,
    target_size: int = 512,
) -> None:
    """Prepare Montgomery County (MC) Chest X-Ray dataset (80 train / 58 test)."""
    mc_raw = raw_dir / "MC"
    if archive is not None:
        extract_archive(archive, mc_raw)
    elif download:
        if url:
            dl_path = raw_dir / "NLM-MontgomeryCXRSet.zip"
            if download_file(url, dl_path, timeout=60):
                extract_archive(dl_path, mc_raw)
        else:
            for sub in (
                "MontgomerySet/CXR_png",
                "MontgomerySet/ManualMask/leftMask",
                "MontgomerySet/ManualMask/rightMask",
            ):
                download_hf_subpath(HF_REPOS["MC"], sub, mc_raw)

    cxr_dir = _find_subdir_containing(mc_raw, "MCUCXR_*.png") if mc_raw.exists() else None
    if cxr_dir is None:
        print(
            "\n[INFO] MC raw files not found.\n"
            "Run with --download, or pass --archive path/to/NLM-MontgomeryCXRSet.zip.\n"
        )
        return

    mc_root = cxr_dir.parent
    left_dir = mc_root / "ManualMask" / "leftMask"
    right_dir = mc_root / "ManualMask" / "rightMask"
    if not left_dir.exists() or not right_dir.exists():
        raise FileNotFoundError(f"Missing ManualMask/leftMask or rightMask under {mc_root}")

    out_root = processed_root / "MC"
    if out_root.exists():
        shutil.rmtree(out_root)

    images = sorted(cxr_dir.glob("MCUCXR_*.png"))
    split_idx = train_count if len(images) > train_count else max(1, round(len(images) * 80 / 138))
    counts = {"train": 0, "val": 0}
    for idx, img_path in enumerate(images):
        left_p = left_dir / img_path.name
        right_p = right_dir / img_path.name
        if not left_p.exists() or not right_p.exists():
            raise FileNotFoundError(f"Missing left/right mask for {img_path.name}")

        split = "train" if idx < split_idx else "val"
        split_dir = out_root / split
        for sub in ("images", "labels", "edges", "masks"):
            (split_dir / sub).mkdir(parents=True, exist_ok=True)

        img = Image.open(img_path).convert("RGB").resize((target_size, target_size), Image.Resampling.BILINEAR)
        left_arr = np.array(Image.open(left_p).convert("L"), dtype=np.uint8) > 127
        right_arr = np.array(Image.open(right_p).convert("L"), dtype=np.uint8) > 127
        combined = ((left_arr | right_arr).astype(np.uint8)) * 255
        lbl_img = Image.fromarray(combined).resize((target_size, target_size), Image.Resampling.NEAREST)
        lbl_bin = (np.array(lbl_img, dtype=np.uint8) > 127).astype(np.uint8)

        sid = img_path.stem
        img.save(split_dir / "images" / f"{sid}.png", format="PNG")
        Image.fromarray(lbl_bin * 255).save(split_dir / "labels" / f"{sid}.png", format="PNG")
        Image.fromarray(compute_edge_map(lbl_bin)).save(split_dir / "edges" / f"{sid}.png", format="PNG")
        Image.fromarray(np.full((target_size, target_size), 255, dtype=np.uint8)).save(
            split_dir / "masks" / f"{sid}.png", format="PNG"
        )
        counts[split] += 1

    if (out_root / "val").exists():
        shutil.copytree(out_root / "val", out_root / "test")

    print(
        f"[OK] MC prepared at {out_root}: "
        f"train={counts['train']}, val={counts['val']}, test={counts['val']}"
    )


def prepare_luna(
    raw_dir: Path,
    processed_root: Path,
    archive: Path | None = None,
    download: bool = False,
    kaggle_token: str | None = None,
    train_count: int = 214,
) -> None:
    """Prepare 2D Lung CT (LUNA / Kaggle finding-lungs-in-ct-data) dataset (214 train / 53 test)."""
    luna_raw = raw_dir / "LUNA"
    if archive is not None:
        extract_archive(archive, luna_raw)
    elif download:
        token = kaggle_token or os.environ.get("KAGGLE_API_TOKEN")
        if not token:
            print(
                "\n[INFO] Kaggle API token required for automatic LUNA download.\n"
                "Pass --kaggle-token <TOKEN> or set $env:KAGGLE_API_TOKEN.\n"
            )
            return
        if not (luna_raw / "2d_images.zip").exists():
            download_kaggle_dataset(
                KAGGLE_LUNA_SLUG,
                luna_raw,
                token=token,
                paths=["2d_images.zip", "2d_masks.zip"],
            )
        for zname in ("2d_images.zip", "2d_masks.zip"):
            zpath = luna_raw / zname
            if zpath.exists():
                extract_archive(zpath, luna_raw / zpath.stem)

    img_dir = _find_subdir_containing(luna_raw, "ID_*.tif") if luna_raw.exists() else None
    if img_dir is None:
        print(
            "\n[INFO] LUNA 2D Lung CT raw files not found.\n"
            "Download from https://www.kaggle.com/kmader/finding-lungs-in-ct-data/data\n"
            "and pass --archive path/to/finding-lungs-in-ct-data.zip.\n"
        )
        return

    mask_dir = img_dir.parent / "2d_masks"
    if not mask_dir.exists():
        raise FileNotFoundError(f"Missing 2d_masks directory next to {img_dir}")

    out_root = processed_root / "LUNA"
    if out_root.exists():
        shutil.rmtree(out_root)

    images = sorted(img_dir.glob("*.tif"))
    counts = {"train": 0, "val": 0}
    for idx, img_p in enumerate(images):
        lbl_p = mask_dir / img_p.name
        if not lbl_p.exists():
            raise FileNotFoundError(f"Missing mask for {img_p.name}")
        split = "train" if idx < train_count else "val"
        clean_and_save_sample(
            sample_id=img_p.stem,
            image_path=img_p,
            label_path=lbl_p,
            mask_path=None,
            out_split_dir=out_root / split,
        )
        counts[split] += 1

    if (out_root / "val").exists():
        shutil.copytree(out_root / "val", out_root / "test")

    print(
        f"[OK] LUNA prepared at {out_root}: "
        f"train={counts['train']}, val={counts['val']}, test={counts['val']}"
    )


def prepare_drishti_gs(
    raw_dir: Path,
    processed_root: Path,
    download: bool = False,
    train_ratio: float = 0.7,
    target_size: int = 512,
) -> None:
    """Prepare Drishti-GS (3-class Optic Disc & Cup) from HF parquet mirror."""
    import io

    import pyarrow.parquet as pq

    drishti_raw = raw_dir / "DRISHTI_GS"
    if download:
        download_hf_subpath(HF_REPOS["DRISHTI_GS"], "data", drishti_raw)

    parquet_files = sorted((drishti_raw / "data").glob("*.parquet")) if (drishti_raw / "data").exists() else []
    if not parquet_files:
        print("\n[INFO] Drishti-GS parquet files not found. Run with --download.\n")
        return

    samples: list[tuple[Image.Image, Image.Image]] = []
    for pf in parquet_files:
        table = pq.read_table(pf)
        for row in table.to_pylist():
            img_bytes = row["pixel_values"]["bytes"]
            lbl_bytes = row["label"]["bytes"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            lbl = Image.open(io.BytesIO(lbl_bytes)).convert("L")
            samples.append((img, lbl))

    out_root = processed_root / "DRISHTI_GS"
    if out_root.exists():
        shutil.rmtree(out_root)

    split_idx = max(1, round(len(samples) * train_ratio))
    counts = {"train": 0, "val": 0}
    for idx, (img, lbl) in enumerate(samples):
        lbl_arr = np.array(lbl, dtype=np.uint8)
        # Crop square ROI centered on optic disc (with 1.8x margin) as described in paper
        ys, xs = np.where(lbl_arr > 0)
        if len(xs) > 0 and len(ys) > 0:
            cx = int((xs.min() + xs.max()) // 2)
            cy = int((ys.min() + ys.max()) // 2)
            half = max(int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.6), 256)
            w, h = img.size
            x0 = max(0, cx - half)
            y0 = max(0, cy - half)
            x1 = min(w, cx + half)
            y1 = min(h, cy + half)
            img = img.crop((x0, y0, x1, y1))
            lbl = lbl.crop((x0, y0, x1, y1))

        img = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
        lbl = lbl.resize((target_size, target_size), Image.Resampling.NEAREST)
        lbl_cls = np.clip(np.array(lbl, dtype=np.uint8), 0, 2)
        edge_bin = compute_edge_map(lbl_cls)

        split = "train" if idx < split_idx else "val"
        split_dir = out_root / split
        for sub in ("images", "labels", "edges", "masks"):
            (split_dir / sub).mkdir(parents=True, exist_ok=True)

        sid = f"{idx:03d}"
        img.save(split_dir / "images" / f"{sid}.png", format="PNG")
        Image.fromarray(lbl_cls).save(split_dir / "labels" / f"{sid}.png", format="PNG")
        Image.fromarray(edge_bin).save(split_dir / "edges" / f"{sid}.png", format="PNG")
        Image.fromarray(np.full((target_size, target_size), 255, dtype=np.uint8)).save(
            split_dir / "masks" / f"{sid}.png", format="PNG"
        )
        counts[split] += 1

    if (out_root / "val").exists():
        shutil.copytree(out_root / "val", out_root / "test")

    print(
        f"[OK] Drishti-GS prepared at {out_root}: "
        f"train={counts['train']}, val={counts['val']}, test={counts['val']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download, clean, and prepare ET-Net datasets.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["DRIVE", "CHASEDB1", "MC", "LUNA", "DRISHTI_GS", "all"],
        help="Dataset to prepare.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Raw data cache directory.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output cleaned dataset directory.",
    )
    parser.add_argument("--archive", type=Path, default=None, help="Optional local .zip/.tar archive.")
    parser.add_argument("--url", type=str, default=None, help="Optional custom download URL.")
    parser.add_argument("--download", action="store_true", help="Attempt to download dataset automatically.")
    parser.add_argument(
        "--kaggle-token",
        type=str,
        default=None,
        help="Optional Kaggle API token (or set KAGGLE_API_TOKEN env var) for Kaggle datasets like LUNA.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset in ("DRIVE", "all"):
        prepare_drive(
            raw_dir=args.raw_dir,
            processed_root=args.processed_dir,
            archive=args.archive if args.dataset == "DRIVE" else None,
            url=args.url if args.dataset == "DRIVE" else None,
            download=args.download,
        )
    if args.dataset in ("CHASEDB1", "all"):
        prepare_chasedb1(
            raw_dir=args.raw_dir,
            processed_root=args.processed_dir,
            archive=args.archive if args.dataset == "CHASEDB1" else None,
            url=args.url if args.dataset == "CHASEDB1" else None,
            download=args.download,
        )
    if args.dataset in ("MC", "all"):
        prepare_mc(
            raw_dir=args.raw_dir,
            processed_root=args.processed_dir,
            archive=args.archive if args.dataset == "MC" else None,
            url=args.url if args.dataset == "MC" else None,
            download=args.download,
        )
    if args.dataset in ("LUNA", "all"):
        prepare_luna(
            raw_dir=args.raw_dir,
            processed_root=args.processed_dir,
            archive=args.archive if args.dataset == "LUNA" else None,
            download=args.download,
            kaggle_token=args.kaggle_token,
        )
    if args.dataset in ("DRISHTI_GS", "all"):
        prepare_drishti_gs(
            raw_dir=args.raw_dir,
            processed_root=args.processed_dir,
            download=args.download,
        )


if __name__ == "__main__":
    main()
