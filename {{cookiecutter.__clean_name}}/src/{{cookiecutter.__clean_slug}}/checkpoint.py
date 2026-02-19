"""Checkpoint save/load for distributed training."""
{%- if cookiecutter.include_ml == 'y' %}

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from {{ cookiecutter.__clean_slug }}.conf import ModelConfig
from {{ cookiecutter.__clean_slug }}.data import DataModule, StandardScaler
from {{ cookiecutter.__clean_slug }}.model import ElasticNetModel


def save_checkpoint(
    accelerator: Any,
    output_dir: str | Path,
    epoch: int,
    metrics: dict[str, float],
    data_module: DataModule,
) -> Path:
    """Save model state, transforms, and metrics.

    Args:
        accelerator: Accelerate Accelerator instance.
        output_dir: Directory to save the checkpoint.
        epoch: Current epoch number.
        metrics: Dictionary of metric values.
        data_module: DataModule with fitted transforms.

    Returns:
        Path to the checkpoint directory.
    """
    ckpt_dir = Path(output_dir) / f"checkpoint-{epoch}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    accelerator.save_state(str(ckpt_dir))

    data_module.save_transforms(ckpt_dir / "transforms")

    meta = {"epoch": epoch, "metrics": metrics}
    (ckpt_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    return ckpt_dir


def load_checkpoint(
    accelerator: Any,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Load checkpoint state into accelerator and return metadata.

    Args:
        accelerator: Accelerate Accelerator instance.
        checkpoint_path: Path to checkpoint directory.

    Returns:
        Metadata dict with epoch and metrics.
    """
    checkpoint_path = Path(checkpoint_path)
    accelerator.load_state(str(checkpoint_path))

    meta_path = checkpoint_path / "metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    return {}


def load_model_for_inference(
    checkpoint_path: str | Path,
    in_features: int,
    model_config: ModelConfig | None = None,
    device: str = "cpu",
) -> tuple[ElasticNetModel, StandardScaler, StandardScaler]:
    """Load a model and transforms for inference without Accelerator.

    Args:
        checkpoint_path: Path to checkpoint directory.
        in_features: Number of input features.
        model_config: Model configuration.
        device: Device to load model onto.

    Returns:
        Tuple of (model, feature_scaler, target_scaler).
    """
    checkpoint_path = Path(checkpoint_path)
    model = ElasticNetModel(in_features, model_config)

    weights_path = checkpoint_path / "model.safetensors"
    if not weights_path.exists():
        weights_path = checkpoint_path / "pytorch_model.bin"

    if weights_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(weights_path))
    else:
        state_dict = torch.load(str(weights_path), map_location=device, weights_only=True)

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    transforms_dir = checkpoint_path / "transforms"
    if transforms_dir.exists():
        feature_scaler.load(transforms_dir / "feature_scaler.json")
        target_scaler.load(transforms_dir / "target_scaler.json")

    return model, feature_scaler, target_scaler
{%- endif %}
