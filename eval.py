"""CLI entrypoint for evaluating ET-Net."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from etnet.config import ExperimentConfig
from etnet.engine.evaluator import run_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ET-Net with sliding-window inference.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth).")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--stride", type=int, default=None, help="Override sliding-window stride.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.stride is not None:
        cfg.eval.stride_size = args.stride

    metrics = run_evaluation(cfg, checkpoint_path=args.checkpoint, split=args.split)
    print(f"\n[ET-Net Evaluation Results ({cfg.data.dataset} / {args.split})]")
    for k, v in metrics.items():
        print(f"  {k:<12s}: {v:.6f}")


if __name__ == "__main__":
    main()
