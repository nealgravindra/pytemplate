"""Report generation by aggregating metrics and rendering a Jinja template."""
{%- if cookiecutter.include_ml == 'y' %}

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml
from jinja2 import Environment, PackageLoader

from {{ cookiecutter.__clean_slug }}.logging import logger


def gather_metrics(outputs_dir: str | Path) -> list[dict]:
    """Glob all metrics.json files from outputs directory.

    Args:
        outputs_dir: Root outputs directory to scan.

    Returns:
        List of metric dictionaries sorted by path.
    """
    outputs_path = Path(outputs_dir)
    results = []
    for metrics_file in sorted(outputs_path.glob("**/metrics.json")):
        data = json.loads(metrics_file.read_text())
        data["_source"] = str(metrics_file)
        results.append(data)
    return results


def render_report(
    outputs_dir: str = "outputs",
    output_path: str = "outputs/report.md",
    config_path: str | None = None,
    wandb_url: str | None = None,
) -> str:
    """Aggregate metrics and render Jinja report.

    Args:
        outputs_dir: Directory to scan for metrics.json files.
        output_path: Where to write the rendered report.
        config_path: Optional path to config file for inclusion.
        wandb_url: Optional W&B run URL.

    Returns:
        Rendered report string.
    """
    all_metrics = gather_metrics(outputs_dir)

    latest = all_metrics[-1] if all_metrics else {}
    metrics = {k: v for k, v in latest.items() if not k.startswith("_")}

    history = []
    for m in all_metrics:
        history.append({
            "name": Path(m.get("_source", "")).parent.name,
            "epoch": m.get("epoch", "N/A"),
            "loss": m.get("train_loss", 0.0),
            "val_loss": m.get("val_loss", 0.0),
            "timestamp": m.get("timestamp", "N/A"),
        })

    config_yaml = ""
    if config_path and Path(config_path).exists():
        config_yaml = Path(config_path).read_text()
    elif config_path:
        config_yaml = f"# Config file not found: {config_path}"

    env = Environment(
        loader=PackageLoader("{{ cookiecutter.__clean_slug }}", "templates"),
        keep_trailing_newline=True,
    )
    template = env.get_template("report.md.j2")
    rendered = template.render(
        project_name="{{ cookiecutter.project_name }}",
        timestamp=datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        config_path=config_path or "N/A",
        metrics=metrics,
        history=history,
        config_yaml=config_yaml,
        wandb_url=wandb_url,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered)
    logger.info(f"Report written to {out}")

    return rendered


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate training report")
    parser.add_argument("--outputs-dir", default="outputs", help="Outputs directory")
    parser.add_argument("--output-path", default="outputs/report.md", help="Report output path")
    parser.add_argument("--config-path", default=None, help="Config file path")
    parser.add_argument("--wandb-url", default=None, help="W&B run URL")
    args = parser.parse_args()

    render_report(
        outputs_dir=args.outputs_dir,
        output_path=args.output_path,
        config_path=args.config_path,
        wandb_url=args.wandb_url,
    )
{%- endif %}
