"""ElasticNet model as a PyTorch nn.Module."""
{%- if cookiecutter.include_ml == 'y' %}

import torch
from torch import Tensor, nn

from {{ cookiecutter.__clean_slug }}.conf import ModelConfig


class ElasticNetModel(nn.Module):
    """Linear model with ElasticNet (L1 + L2) regularization.

    Args:
        in_features: Number of input features.
        config: Model configuration with alpha and l1_ratio.
    """

    def __init__(self, in_features: int, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass returning predictions."""
        return self.linear(x)

    def regularization_loss(self) -> Tensor:
        """Compute ElasticNet regularization penalty."""
        l1 = self.linear.weight.abs().sum()
        l2 = (self.linear.weight ** 2).sum()
        return self.config.alpha * (
            self.config.l1_ratio * l1 + (1 - self.config.l1_ratio) * 0.5 * l2
        )
{%- endif %}
