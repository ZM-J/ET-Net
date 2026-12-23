"""Unit tests for dataset cleaning and edge map generation."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from etnet.data import build_dataset
from scripts.prepare_datasets import (
    REFUGE_ARCHIVES,
    clean_and_save_sample,
    compute_edge_map,
    prepare_refuge,
)


def test_compute_edge_map_binary() -> None:
    label = np.zeros((16, 16), dtype=np.uint8)
    label[4:12, 4:12] = 1
    edge = compute_edge_map(label)
    assert edge.dtype == np.uint8
    assert set(np.unique(edge)).issubset({0, 255})
    assert edge.sum() > 0


def test_clean_and_load_dataset(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    img_path = raw_dir / "sample.jpg"
    lbl_path = raw_dir / "sample_lbl.png"

    Image.new("RGB", (160, 160), color=(120, 80, 60)).save(img_path)
    lbl_arr = np.zeros((160, 160), dtype=np.uint8)
    lbl_arr[40:120, 40:120] = 255
    Image.fromarray(lbl_arr).save(lbl_path)

    split_dir = tmp_path / "processed" / "DRIVE" / "train"
    clean_and_save_sample("01", img_path, split_dir, label_path=lbl_path)

    ds = build_dataset("DRIVE", tmp_path / "processed", split="train", mode="train", crop_size=128)
    item = ds[0]
    assert item["image"].shape == (3, 128, 128)
    assert item["label"].shape == (128, 128)
    assert item["edge"].shape == (128, 128)
    assert set(torch.unique(item["label"]).tolist()).issubset({0, 1})


def test_prepare_refuge_from_zips(tmp_path: Path) -> None:
    refuge_dir = tmp_path / "refuge_zips"
    refuge_dir.mkdir()

    # Build minimal synthetic 3-class BMP masks ({255: bg, 128: disc ring, 0: cup})
    img_buf = io.BytesIO()
    Image.new("RGB", (600, 600), color=(180, 100, 60)).save(img_buf, format="JPEG")
    img_bytes = img_buf.getvalue()

    mask_arr = np.full((600, 600), 255, dtype=np.uint8)
    mask_arr[200:400, 200:400] = 128
    mask_arr[260:340, 260:340] = 0
    mask_buf = io.BytesIO()
    Image.fromarray(mask_arr).save(mask_buf, format="BMP")
    mask_bytes = mask_buf.getvalue()

    split_members = [
        ("train_images", "Training400/Glaucoma/g0001.jpg", img_bytes),
        ("train_masks", "Annotation-Training400/Disc_Cup_Masks/Glaucoma/g0001.bmp", mask_bytes),
        ("val_images", "REFUGE-Validation400/V0001.jpg", img_bytes),
        ("val_masks", "REFUGE-Validation400-GT/Disc_Cup_Masks/V0001.bmp", mask_bytes),
        ("test_images", "Test400/T0001.jpg", img_bytes),
        ("test_masks", "REFUGE-Test-GT/Disc_Cup_Masks/G/T0001.bmp", mask_bytes),
    ]
    for key, member_path, payload in split_members:
        zip_path = refuge_dir / REFUGE_ARCHIVES[key]["filename"]
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr(member_path, payload)
            # Add macOS metadata entry that must be ignored
            zf.writestr(f"__MACOSX/{member_path}", b"junk")

    processed_dir = tmp_path / "processed"
    prepare_refuge(
        raw_dir=tmp_path / "raw",
        processed_root=processed_dir,
        refuge_dir=refuge_dir,
        target_size=128,
        verify_sha256=False,
    )

    for split in ("train", "val", "test"):
        ds = build_dataset(
            "REFUGE",
            processed_dir,
            split=split,
            mode="eval",
            crop_size=128,
            num_classes=3,
        )
        assert len(ds) == 1
        item = ds[0]
        assert item["image"].shape == (3, 128, 128)
        assert item["label"].shape == (128, 128)
        assert item["edge"].shape == (128, 128)
        unique_classes = set(torch.unique(item["label"]).tolist())
        assert unique_classes == {0, 1, 2}
        assert item["edge"].sum().item() > 0
