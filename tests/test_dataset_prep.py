"""Unit tests for dataset cleaning and edge map generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from etnet.data import build_dataset
from scripts.prepare_datasets import clean_and_save_sample, compute_edge_map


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
