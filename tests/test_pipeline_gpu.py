"""End-to-end GPU smoke test for Trainer, Evaluator, Predictor, and release export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from etnet.config import DataConfig, EvalConfig, ExperimentConfig, ModelConfig, TrainConfig
from etnet.engine.evaluator import run_evaluation
from etnet.engine.predictor import predict_dataset
from etnet.engine.trainer import Trainer
from scripts.export_release import export_checkpoint
from scripts.prepare_datasets import clean_and_save_sample


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_full_pipeline_gpu_smoke(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    processed_dir = tmp_path / "processed"

    rng = np.random.default_rng(0)
    for split, count in (("train", 2), ("val", 1), ("test", 1)):
        for idx in range(count):
            sid = f"{idx:02d}"
            img_arr = rng.integers(0, 255, size=(544, 544, 3), dtype=np.uint8)
            lbl_arr = np.zeros((544, 544), dtype=np.uint8)
            lbl_arr[120:400, 120:400] = 255

            img_p = raw_dir / f"{split}_{sid}.png"
            lbl_p = raw_dir / f"{split}_{sid}_lbl.png"
            Image.fromarray(img_arr).save(img_p)
            Image.fromarray(lbl_arr).save(lbl_p)
            clean_and_save_sample(
                sid,
                img_p,
                processed_dir / "DRIVE" / split,
                label_path=lbl_p if split != "test" else None,
            )

    cfg = ExperimentConfig(
        name="smoke_gpu",
        output_dir=str(tmp_path / "outputs"),
        device="cuda",
        model=ModelConfig(pretrained_encoder=False, output_stride_16=True),
        data=DataConfig(dataset="DRIVE", data_root=str(processed_dir), crop_size=512, num_workers=0),
        train=TrainConfig(epochs=2, batch_size=2, grad_accum_steps=2, amp=True, val_interval=1, save_interval=2),
        eval=EvalConfig(crop_size=512, stride_size=64, batch_size=2),
    )

    trainer = Trainer(cfg)
    metrics = trainer.fit()
    assert "auc" in metrics and "dice" in metrics

    ckpt_path = Path(cfg.output_dir) / cfg.name / "checkpoints" / "best.pth"
    assert ckpt_path.exists()

    eval_metrics = run_evaluation(cfg, checkpoint_path=ckpt_path, split="val")
    assert 0.0 <= eval_metrics["auc"] <= 1.0

    pred_dir = predict_dataset(cfg, checkpoint_path=ckpt_path, split="test", save_visuals=True)
    assert (pred_dir / "binary" / "00.png").exists()
    assert (pred_dir / "prob" / "00.png").exists()
    assert (pred_dir / "visuals" / "00.png").exists()

    release_pth = tmp_path / "dist" / "etnet-smoke.pth"
    export_checkpoint(ckpt_path, release_pth)
    assert release_pth.exists()
    assert release_pth.with_suffix(".pth.sha256").exists()
