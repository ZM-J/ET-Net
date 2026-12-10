"""Package a trained checkpoint into a lightweight release artifact with SHA-256 checksum."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_checkpoint(checkpoint_path: Path, output_path: Path) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        payload = {
            "model_state_dict": {k.removeprefix("module."): v.cpu() for k, v in state_dict.items()},
            "epoch": ckpt.get("epoch"),
            "best_dice": ckpt.get("best_dice"),
            "config": ckpt.get("config"),
        }
    else:
        payload = {
            "model_state_dict": {k.removeprefix("module."): v.cpu() for k, v in ckpt.items()},
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    digest = sha256_file(output_path)

    checksum_path = output_path.with_suffix(output_path.suffix + ".sha256")
    checksum_path.write_text(f"{digest}  {output_path.name}\n", encoding="utf-8")

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Exported release weights: {output_path} ({size_mb:.2f} MB)")
    print(f"[OK] SHA-256: {digest}")
    print(f"[OK] Checksum file: {checksum_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export lightweight model weights for GitHub Release.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to training checkpoint (e.g. best.pth).")
    parser.add_argument("--output", type=Path, required=True, help="Output release .pth path.")
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
