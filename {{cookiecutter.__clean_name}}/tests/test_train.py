{%- if cookiecutter.include_ml == 'y' %}
"""Tests for training loop."""

from {{ cookiecutter.__clean_slug }}.train import train


def test_train_single_epoch(train_config):
    """Training runs for configured epochs and returns metrics."""
    metrics = train(train_config)

    assert "train_loss" in metrics
    assert "val_loss" in metrics
    assert "epoch" in metrics
    assert metrics["epoch"] == train_config.epochs - 1
    assert metrics["train_loss"] > 0
    assert metrics["val_loss"] > 0
{%- endif %}
