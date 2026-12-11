"""Generic Kaggle dataset downloader accepting a Kaggle API token via CLI or environment variable.

Never hardcode or commit your Kaggle token. Pass it at runtime:
    # Option 1: Environment variable (recommended)
    $env:KAGGLE_API_TOKEN = "your_kaggle_token"
    uv run scripts/download_kaggle.py --dataset kmader/finding-lungs-in-ct-data --out data/raw/LUNA

    # Option 2: CLI flag
    uv run scripts/download_kaggle.py --dataset kmader/finding-lungs-in-ct-data --token your_kaggle_token --out data/raw/LUNA
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import kagglehub


def download_kaggle(
    dataset: str,
    out_dir: Path,
    token: str | None = None,
    paths: list[str] | None = None,
) -> Path:
    """Download a Kaggle dataset (or specific sub-paths) into out_dir using KAGGLE_API_TOKEN."""
    resolved_token = (token or os.environ.get("KAGGLE_API_TOKEN") or "").strip()
    if not resolved_token:
        raise RuntimeError(
            "Missing Kaggle API token. Pass --token <TOKEN> or set KAGGLE_API_TOKEN."
        )

    os.environ["KAGGLE_API_TOKEN"] = resolved_token
    out_dir.mkdir(parents=True, exist_ok=True)

    if paths:
        for subpath in paths:
            cached: Path | None = None
            for attempt in range(1, 6):
                try:
                    cached = Path(kagglehub.dataset_download(dataset, path=subpath))
                    break
                except Exception as exc:
                    if attempt == 5:
                        raise
                    print(f"[WARN] Attempt {attempt}/5 failed for {subpath} ({exc}), resuming...")
            assert cached is not None
            dest = out_dir / cached.name
            if cached.is_dir():
                shutil.copytree(cached, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(cached, dest)
    else:
        cached = Path(kagglehub.dataset_download(dataset))
        shutil.copytree(cached, out_dir, dirs_exist_ok=True)

    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a Kaggle dataset using an API token.")
    parser.add_argument("--dataset", type=str, required=True, help="Kaggle dataset slug (e.g. kmader/finding-lungs-in-ct-data).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--token", type=str, default=None, help="Kaggle API token (or set KAGGLE_API_TOKEN).")
    parser.add_argument("--paths", nargs="*", default=None, help="Optional specific files/subpaths to download.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = download_kaggle(args.dataset, args.out, token=args.token, paths=args.paths)
    print(f"[OK] Downloaded {args.dataset} to {out}")


if __name__ == "__main__":
    main()
