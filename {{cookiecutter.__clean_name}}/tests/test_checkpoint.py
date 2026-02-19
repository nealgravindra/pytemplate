{%- if cookiecutter.include_ml == 'y' %}
"""Tests for checkpoint save/load."""

import json
from pathlib import Path

import torch
from accelerate import Accelerator

from {{ cookiecutter.__clean_slug }}.checkpoint import load_checkpoint, save_checkpoint
from {{ cookiecutter.__clean_slug }}.conf import DataConfig, ModelConfig
from {{ cookiecutter.__clean_slug }}.data import DataModule
from {{ cookiecutter.__clean_slug }}.model import ElasticNetModel


def test_save_load_checkpoint(tmp_path):
    """Checkpoint round-trips: weights, transforms, and metadata."""
    accelerator = Accelerator(cpu=True)

    model = ElasticNetModel(in_features=10)
    optimizer = torch.optim.Adam(model.parameters())
    model, optimizer = accelerator.prepare(model, optimizer)

    dm = DataModule(DataConfig(val_split=0.2, seed=42))
    dm.setup()

    metrics = {"train_loss": 0.5, "val_loss": 0.6}
    ckpt_dir = save_checkpoint(accelerator, tmp_path, epoch=3, metrics=metrics, data_module=dm)

    assert ckpt_dir.exists()
    assert (ckpt_dir / "metadata.json").exists()
    assert (ckpt_dir / "transforms" / "feature_scaler.json").exists()

    meta = json.loads((ckpt_dir / "metadata.json").read_text())
    assert meta["epoch"] == 3
    assert meta["metrics"]["train_loss"] == 0.5

    # Load back
    accelerator2 = Accelerator(cpu=True)
    model2 = ElasticNetModel(in_features=10)
    optimizer2 = torch.optim.Adam(model2.parameters())
    model2, optimizer2 = accelerator2.prepare(model2, optimizer2)

    loaded_meta = load_checkpoint(accelerator2, ckpt_dir)
    assert loaded_meta["epoch"] == 3
{%- endif %}
