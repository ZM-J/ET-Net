"""CLI entrypoint for running ET-Net inference and saving visualizations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from etnet.config import ExperimentConfig
from etnet.engine.predictor import predict_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ET-Net inference on a dataset split.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth).")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--no-visuals", action="store_true", help="Skip saving 4-panel visual figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    out_dir = predict_dataset(
        cfg,
        checkpoint_path=args.checkpoint,
        split=args.split,
        save_visuals=not args.no_visuals,
    )
    print(f"[ET-Net] Predictions saved to: {out_dir}")


if __name__ == "__main__":
    main()
