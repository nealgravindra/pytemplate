"""AutoGluon tabular AutoML wrapper."""
{%- if cookiecutter.include_ml == 'y' %}

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
from autogluon.tabular import TabularPredictor

from {{ cookiecutter.__clean_slug }}.conf import AutoMLConfig
from {{ cookiecutter.__clean_slug }}.logging import logger


def run_automl(config: AutoMLConfig) -> dict[str, float]:
    """Run AutoGluon tabular prediction.

    Args:
        config: AutoML configuration.

    Returns:
        Dictionary of evaluation metrics.
    """
    if config.data.data_path is None:
        from sklearn.datasets import load_diabetes

        bunch = load_diabetes(as_frame=True)
        df = pl.from_pandas(bunch.frame)
    else:
        df = pl.read_csv(config.data.data_path)

    n = len(df)
    split = int(n * (1 - config.data.val_split))
    train_df = df[:split].to_pandas()
    val_df = df[split:].to_pandas()

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictor = TabularPredictor(
        label=config.label_column,
        path=str(output_dir / "predictor"),
    )
    predictor.fit(
        train_data=train_df,
        presets=config.preset,
        time_limit=config.time_limit,
    )

    metrics = predictor.evaluate(val_df)
    if isinstance(metrics, dict):
        results = {k: float(v) for k, v in metrics.items()}
    else:
        results = {"score": float(metrics)}

    leaderboard = predictor.leaderboard(val_df, silent=True)
    logger.info(f"AutoML leaderboard:\n{leaderboard}")

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    logger.info(f"Saved metrics to {metrics_path}")

    return results


if __name__ == "__main__":
    from jsonargparse import CLI

    CLI(run_automl, as_positional=False)
{%- endif %}
