{%- if cookiecutter.include_ml == 'y' %}
"""Shared fixtures for ML pipeline tests."""

from pathlib import Path

import polars as pl
import pytest
import torch

from {{ cookiecutter.__clean_slug }}.conf import (
    AutoMLConfig,
    DataConfig,
    InferenceConfig,
    ModelConfig,
    TrainConfig,
)


@pytest.fixture
def data_config():
    """Minimal data config."""
    return DataConfig(val_split=0.2, seed=42)


@pytest.fixture
def model_config():
    """Default model config."""
    return ModelConfig(alpha=1.0, l1_ratio=0.5)


@pytest.fixture
def train_config(tmp_path):
    """Training config pointed at tmp_path."""
    return TrainConfig(
        data=DataConfig(val_split=0.2, seed=42),
        model=ModelConfig(alpha=0.1, l1_ratio=0.5),
        epochs=2,
        lr=1e-2,
        batch_size=32,
        output_dir=str(tmp_path / "train_output"),
        use_wandb=False,
    )


@pytest.fixture
def inference_config(tmp_path):
    """Inference config."""
    return InferenceConfig(
        checkpoint_path=str(tmp_path / "checkpoint"),
        output_path=str(tmp_path / "predictions.csv"),
    )


@pytest.fixture
def automl_config(tmp_path):
    """AutoML config with short time limit."""
    return AutoMLConfig(
        data=DataConfig(val_split=0.2, seed=42),
        label_column="target",
        preset="medium_quality",
        time_limit=30,
        output_dir=str(tmp_path / "automl_output"),
    )


@pytest.fixture
def synthetic_diabetes_df():
    """Small synthetic dataset mimicking sklearn diabetes."""
    n = 100
    rng = torch.Generator().manual_seed(42)
    features = torch.randn(n, 10, generator=rng)
    target = features @ torch.randn(10, generator=rng) + torch.randn(n, generator=rng) * 0.1

    cols = {f"s{i}": features[:, i].numpy() for i in range(10)}
    cols["target"] = target.numpy()
    return pl.DataFrame(cols)


@pytest.fixture
def tmp_output_dir(tmp_path):
    """Temporary output directory."""
    out = tmp_path / "outputs"
    out.mkdir()
    return out
{%- endif %}
