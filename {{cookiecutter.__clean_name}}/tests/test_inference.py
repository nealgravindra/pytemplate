{%- if cookiecutter.include_ml == 'y' %}
"""Tests for inference."""

from pathlib import Path

import torch

from {{ cookiecutter.__clean_slug }}.conf import DataConfig, InferenceConfig
from {{ cookiecutter.__clean_slug }}.data import DataModule
from {{ cookiecutter.__clean_slug }}.model import ElasticNetModel


def test_inference_with_dummy_checkpoint(tmp_path):
    """Inference produces predictions CSV from a dummy checkpoint."""
    from safetensors.torch import save_file

    # Create a dummy checkpoint
    ckpt_dir = tmp_path / "checkpoint"
    ckpt_dir.mkdir()

    model = ElasticNetModel(in_features=10)
    save_file(model.state_dict(), str(ckpt_dir / "model.safetensors"))

    # Save transforms
    dm = DataModule(DataConfig(val_split=0.2, seed=42))
    dm.setup()
    dm.save_transforms(ckpt_dir / "transforms")

    # Run inference
    from {{ cookiecutter.__clean_slug }}.inference import run_inference

    config = InferenceConfig(
        checkpoint_path=str(ckpt_dir),
        output_path=str(tmp_path / "preds.csv"),
    )
    result = run_inference(config)

    assert len(result) > 0
    assert "prediction" in result.columns
    assert Path(tmp_path / "preds.csv").exists()
{%- endif %}
