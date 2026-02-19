{%- if cookiecutter.include_ml == 'y' %}
"""Tests for configuration models."""

import json
from pathlib import Path

import pytest
import yaml

from {{ cookiecutter.__clean_slug }}.conf import (
    AutoMLConfig,
    DataConfig,
    InferenceConfig,
    ModelConfig,
    TrainConfig,
    load_config_from_yaml,
)


def test_data_config_defaults():
    """DataConfig has sensible defaults."""
    cfg = DataConfig()
    assert cfg.data_path is None
    assert cfg.val_split == 0.2
    assert cfg.seed == 42


def test_model_config_defaults():
    """ModelConfig defaults to ElasticNet 50/50 mix."""
    cfg = ModelConfig()
    assert cfg.alpha == 1.0
    assert cfg.l1_ratio == 0.5


def test_train_config_defaults():
    """TrainConfig composes sub-configs."""
    cfg = TrainConfig()
    assert cfg.epochs == 50
    assert cfg.lr == 1e-3
    assert isinstance(cfg.data, DataConfig)
    assert isinstance(cfg.model, ModelConfig)


def test_inference_config_required_fields():
    """InferenceConfig requires checkpoint_path."""
    with pytest.raises(Exception):
        InferenceConfig()

    cfg = InferenceConfig(checkpoint_path="/tmp/ckpt")
    assert cfg.checkpoint_path == "/tmp/ckpt"


def test_automl_config_defaults():
    """AutoMLConfig has sensible defaults."""
    cfg = AutoMLConfig()
    assert cfg.label_column == "target"
    assert cfg.time_limit == 60


def test_yaml_round_trip(tmp_path):
    """Config can be serialized to YAML and loaded back."""
    cfg = TrainConfig(epochs=10, lr=0.01)
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.dump(json.loads(cfg.model_dump_json())))

    loaded = load_config_from_yaml(TrainConfig, yaml_path)
    assert loaded.epochs == 10
    assert loaded.lr == 0.01


def test_load_config_from_yaml_empty(tmp_path):
    """Loading empty YAML gives defaults."""
    yaml_path = tmp_path / "empty.yaml"
    yaml_path.write_text("")
    cfg = load_config_from_yaml(TrainConfig, yaml_path)
    assert cfg.epochs == 50
{%- endif %}
