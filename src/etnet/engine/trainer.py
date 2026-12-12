"""Training engine for ET-Net."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from etnet.config import ExperimentConfig
from etnet.data import build_dataset
from etnet.engine.evaluator import evaluate_model
from etnet.losses import lovasz_softmax
from etnet.models import ETNet
from etnet.utils.seed import seed_everything


class Trainer:
    """Manages ET-Net training, validation, checkpointing, and TensorBoard logging."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        seed_everything(cfg.train.seed)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and cfg.device == "cuda" else "cpu"
        )
        self.exp_dir = Path(cfg.output_dir) / cfg.name
        self.ckpt_dir = self.exp_dir / "checkpoints"
        self.tb_dir = self.exp_dir / "tb_logs"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.tb_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_yaml(self.exp_dir / "config.yaml")

        self.model = ETNet(cfg.model).to(self.device)
        self.train_dataset = build_dataset(
            dataset_name=cfg.data.dataset,
            data_root=cfg.data.data_root,
            split="train",
            mode="train",
            crop_size=cfg.data.crop_size,
            use_clahe=cfg.data.use_clahe,
            num_classes=cfg.model.num_classes,
        )
        self.val_dataset = build_dataset(
            dataset_name=cfg.data.dataset,
            data_root=cfg.data.data_root,
            split="val",
            mode="eval",
            crop_size=cfg.eval.crop_size,
            use_clahe=cfg.data.use_clahe,
            num_classes=cfg.model.num_classes,
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            drop_last=(len(self.train_dataset) > cfg.train.batch_size),
            num_workers=cfg.data.num_workers,
            pin_memory=(self.device.type == "cuda"),
            persistent_workers=(cfg.data.num_workers > 0),
        )

        self.optimizer = Adam(
            self.model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
        self.grad_accum_steps = max(1, cfg.train.grad_accum_steps)
        steps_per_epoch = max(1, (len(self.train_loader) + self.grad_accum_steps - 1) // self.grad_accum_steps)
        total_iters = steps_per_epoch * cfg.train.epochs
        self.scheduler = LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: max(0.0, 1.0 - step / total_iters) ** cfg.train.scheduler_power,
        )
        self.use_amp = cfg.train.amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.writer = SummaryWriter(log_dir=str(self.tb_dir))
        self.start_epoch = 1
        self.best_dice = -1.0

        if cfg.train.resume:
            self._load_checkpoint(Path(cfg.train.resume))

        self.metrics_csv = self.exp_dir / "metrics.csv"
        if not self.metrics_csv.exists():
            with self.metrics_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["epoch", "train_loss", "train_edge_loss", "train_seg_loss", "auc", "accuracy", "dice", "miou", "sensitivity", "specificity"]
                )

    def _load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        self.best_dice = float(ckpt.get("best_dice", -1.0))

    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        torch.save(
            {
                "epoch": epoch,
                "best_dice": self.best_dice,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "config": self.cfg.to_dict(),
            },
            path,
        )

    def train_one_epoch(self, epoch: int) -> tuple[float, float, float]:
        self.model.train()
        total_loss = 0.0
        total_edge_loss = 0.0
        total_seg_loss = 0.0

        self.optimizer.zero_grad(set_to_none=True)
        num_batches = len(self.train_loader)
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.cfg.train.epochs}", leave=False)
        for batch_idx, batch in enumerate(pbar, start=1):
            images = batch["image"].float().to(self.device, non_blocking=True)
            labels = batch["label"].long().to(self.device, non_blocking=True)
            edges = batch["edge"].long().to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                pred_edge, pred_seg = self.model(images)
                loss_edge = lovasz_softmax(pred_edge, edges)
                loss_seg = lovasz_softmax(pred_seg, labels)
                alpha = self.cfg.train.combine_alpha
                loss = alpha * loss_seg + (1.0 - alpha) * loss_edge
                scaled_loss = loss / self.grad_accum_steps

            self.scaler.scale(scaled_loss).backward()

            if (batch_idx % self.grad_accum_steps == 0) or (batch_idx == num_batches):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()

            total_loss += float(loss.item())
            total_edge_loss += float(loss_edge.item())
            total_seg_loss += float(loss_seg.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{self.optimizer.param_groups[0]['lr']:.2e}")

        n = max(1, num_batches)
        return total_loss / n, total_edge_loss / n, total_seg_loss / n

    def fit(self) -> dict[str, float]:
        print(f"[ET-Net] Device: {self.device} | Experiment: {self.exp_dir}")
        print(f"[ET-Net] Train samples: {len(self.train_dataset)} | Val samples: {len(self.val_dataset)}")

        last_val_metrics: dict[str, float] = {}
        for epoch in range(self.start_epoch, self.cfg.train.epochs + 1):
            t0 = time.time()
            train_loss, edge_loss, seg_loss = self.train_one_epoch(epoch)
            dt = time.time() - t0

            self.writer.add_scalar("Train/loss", train_loss, epoch)
            self.writer.add_scalar("Train/edge_loss", edge_loss, epoch)
            self.writer.add_scalar("Train/seg_loss", seg_loss, epoch)
            self.writer.add_scalar("Train/lr", self.optimizer.param_groups[0]["lr"], epoch)

            should_val = (epoch % self.cfg.train.val_interval == 0) or (epoch == self.cfg.train.epochs)
            if should_val:
                val_metrics = evaluate_model(
                    model=self.model,
                    dataset=self.val_dataset,
                    device=self.device,
                    crop_size=self.cfg.eval.crop_size,
                    stride_size=self.cfg.eval.stride_size,
                    batch_size=self.cfg.eval.batch_size,
                    threshold=self.cfg.eval.threshold,
                    amp=self.cfg.train.amp,
                    num_classes=self.cfg.model.num_classes,
                )
                last_val_metrics = val_metrics
                for k, v in val_metrics.items():
                    self.writer.add_scalar(f"Val/{k}", v, epoch)

                print(
                    f"Epoch {epoch:03d}/{self.cfg.train.epochs:03d} ({dt:.1f}s) | "
                    f"Loss: {train_loss:.4f} | "
                    f"AUC: {val_metrics['auc']:.4f} | Acc: {val_metrics['accuracy']:.4f} | "
                    f"Dice: {val_metrics['dice']:.4f} | mIoU: {val_metrics['miou']:.4f}"
                )

                with self.metrics_csv.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(
                        [
                            epoch,
                            f"{train_loss:.6f}",
                            f"{edge_loss:.6f}",
                            f"{seg_loss:.6f}",
                            f"{val_metrics['auc']:.6f}",
                            f"{val_metrics['accuracy']:.6f}",
                            f"{val_metrics['dice']:.6f}",
                            f"{val_metrics['miou']:.6f}",
                            f"{val_metrics['sensitivity']:.6f}",
                            f"{val_metrics['specificity']:.6f}",
                        ]
                    )

                if val_metrics["dice"] > self.best_dice:
                    self.best_dice = val_metrics["dice"]
                    self._save_checkpoint(self.ckpt_dir / "best.pth", epoch)
                    print(f"  -> Saved new best checkpoint (Dice={self.best_dice:.4f})")
            else:
                print(
                    f"Epoch {epoch:03d}/{self.cfg.train.epochs:03d} ({dt:.1f}s) | Loss: {train_loss:.4f}"
                )

            self._save_checkpoint(self.ckpt_dir / "last.pth", epoch)
            if epoch % self.cfg.train.save_interval == 0:
                self._save_checkpoint(self.ckpt_dir / f"epoch_{epoch:03d}.pth", epoch)

        self.writer.close()
        return last_val_metrics
