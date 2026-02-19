{%- if cookiecutter.include_ml == 'y' %}
"""Tests for AutoGluon wrapper."""

import json
from pathlib import Path

import pytest

from {{ cookiecutter.__clean_slug }}.automl import run_automl
from {{ cookiecutter.__clean_slug }}.conf import AutoMLConfig, DataConfig


@pytest.mark.slow
def test_automl_on_diabetes(tmp_path):
    """AutoGluon runs on diabetes data and saves metrics."""
    config = AutoMLConfig(
        data=DataConfig(val_split=0.2, seed=42),
        label_column="target",
        preset="medium_quality",
        time_limit=30,
        output_dir=str(tmp_path / "automl"),
    )

    results = run_automl(config)
    assert isinstance(results, dict)
    assert len(results) > 0

    metrics_path = tmp_path / "automl" / "metrics.json"
    assert metrics_path.exists()
    saved = json.loads(metrics_path.read_text())
    assert len(saved) > 0
{%- endif %}
