"""CLI entrypoint for training ET-Net."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from etnet.config import ExperimentConfig
from etnet.engine.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ET-Net on a prepared dataset.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--name", type=str, default=None, help="Override experiment name.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override gradient accumulation steps.")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing in Encoder.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from.")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.name is not None:
        cfg.name = args.name
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        cfg.train.grad_accum_steps = args.grad_accum_steps
    if args.grad_checkpoint:
        cfg.model.grad_checkpoint = True
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.resume is not None:
        cfg.train.resume = args.resume
    if args.no_amp:
        cfg.train.amp = False

    trainer = Trainer(cfg)
    trainer.fit()


if __name__ == "__main__":
    main()
