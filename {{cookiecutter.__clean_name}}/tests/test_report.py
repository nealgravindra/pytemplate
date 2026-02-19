{%- if cookiecutter.include_ml == 'y' %}
"""Tests for report generation."""

import json
from pathlib import Path

from {{ cookiecutter.__clean_slug }}.report import gather_metrics, render_report


def test_gather_metrics_empty(tmp_path):
    """gather_metrics returns empty list when no metrics exist."""
    results = gather_metrics(tmp_path)
    assert results == []


def test_gather_metrics_finds_files(tmp_path):
    """gather_metrics finds nested metrics.json files."""
    d1 = tmp_path / "run1"
    d1.mkdir()
    (d1 / "metrics.json").write_text(json.dumps({"train_loss": 0.5, "val_loss": 0.6}))

    d2 = tmp_path / "run2"
    d2.mkdir()
    (d2 / "metrics.json").write_text(json.dumps({"train_loss": 0.3, "val_loss": 0.4}))

    results = gather_metrics(tmp_path)
    assert len(results) == 2


def test_render_report_produces_markdown(tmp_path):
    """render_report generates a markdown file with expected sections."""
    # Create mock metrics
    run_dir = tmp_path / "outputs" / "train" / "checkpoint-0"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(
        json.dumps({"epoch": 0, "train_loss": 0.5, "val_loss": 0.6, "timestamp": "2024-01-01"})
    )

    output_path = tmp_path / "report.md"
    rendered = render_report(
        outputs_dir=str(tmp_path / "outputs"),
        output_path=str(output_path),
    )

    assert output_path.exists()
    assert "Training Report" in rendered
    assert "Latest Results" in rendered
    assert "Training History" in rendered
    assert "Configuration" in rendered
{%- endif %}
