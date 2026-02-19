{%- if cookiecutter.include_ml == 'y' %}
"""Tests for ElasticNet model."""

import torch

from {{ cookiecutter.__clean_slug }}.conf import ModelConfig
from {{ cookiecutter.__clean_slug }}.model import ElasticNetModel


def test_forward_pass_shape():
    """Model output shape matches (batch, 1)."""
    model = ElasticNetModel(in_features=10)
    x = torch.randn(32, 10)
    out = model(x)
    assert out.shape == (32, 1)


def test_forward_single_sample():
    """Model handles single sample."""
    model = ElasticNetModel(in_features=5)
    x = torch.randn(1, 5)
    out = model(x)
    assert out.shape == (1, 1)


def test_regularization_loss_positive():
    """Regularization loss is non-negative."""
    model = ElasticNetModel(in_features=10)
    reg = model.regularization_loss()
    assert reg.item() >= 0


def test_regularization_varies_with_alpha():
    """Higher alpha produces higher regularization loss."""
    x = torch.randn(10, 5)

    model_low = ElasticNetModel(in_features=5, config=ModelConfig(alpha=0.1))
    model_high = ElasticNetModel(in_features=5, config=ModelConfig(alpha=10.0))

    # Copy weights so comparison is fair
    model_high.load_state_dict(model_low.state_dict())

    assert model_high.regularization_loss().item() > model_low.regularization_loss().item()


def test_l1_ratio_extremes():
    """l1_ratio=1 is pure L1, l1_ratio=0 is pure L2."""
    model_l1 = ElasticNetModel(in_features=5, config=ModelConfig(alpha=1.0, l1_ratio=1.0))
    model_l2 = ElasticNetModel(in_features=5, config=ModelConfig(alpha=1.0, l1_ratio=0.0))

    # Both should produce non-negative regularization
    assert model_l1.regularization_loss().item() >= 0
    assert model_l2.regularization_loss().item() >= 0
{%- endif %}
