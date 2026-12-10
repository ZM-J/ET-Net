"""Configuration dataclasses and YAML loader for ET-Net experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    encoder_channels: list[int] = field(default_factory=lambda: [64, 128, 256, 512])
    decoder_channels: list[int] = field(default_factory=lambda: [256, 128, 64])
    egm_edge_classes: int = 2
    egm_feature_base: int = 64
    wam_feature_base: int = 64
    num_classes: int = 2
    pretrained_encoder: bool = True
    encoder_weights_path: str | None = None
    output_stride_16: bool = True
    grad_checkpoint: bool = False


@dataclass
class DataConfig:
    dataset: str = "DRIVE"
    data_root: str = "data/processed"
    crop_size: int = 512
    num_workers: int = 4
    use_clahe: bool = False


@dataclass
class TrainConfig:
    epochs: int = 300
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 5e-3
    weight_decay: float = 5e-4
    scheduler_power: float = 0.9
    combine_alpha: float = 0.3
    amp: bool = True
    seed: int = 42
    save_interval: int = 30
    val_interval: int = 5
    resume: str | None = None


@dataclass
class EvalConfig:
    crop_size: int = 512
    stride_size: int = 64
    batch_size: int = 4
    threshold: float = 0.5


@dataclass
class ExperimentConfig:
    name: str = "etnet_drive"
    output_dir: str = "outputs"
    device: str = "cuda"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        return cls(
            name=raw.get("name", "etnet_exp"),
            output_dir=raw.get("output_dir", "outputs"),
            device=raw.get("device", "cuda"),
            model=ModelConfig(**(raw.get("model") or {})),
            data=DataConfig(**(raw.get("data") or {})),
            train=TrainConfig(**(raw.get("train") or {})),
            eval=EvalConfig(**(raw.get("eval") or {})),
        )
