"""Run inference using a saved checkpoint."""
{%- if cookiecutter.include_ml == 'y' %}

from __future__ import annotations

from pathlib import Path

import polars as pl
import torch

from {{ cookiecutter.__clean_slug }}.checkpoint import load_model_for_inference
from {{ cookiecutter.__clean_slug }}.conf import InferenceConfig
from {{ cookiecutter.__clean_slug }}.logging import logger


def run_inference(config: InferenceConfig) -> pl.DataFrame:
    """Load checkpoint, apply transforms, and save predictions.

    Args:
        config: Inference configuration.

    Returns:
        DataFrame with predictions.
    """
    model, feature_scaler, target_scaler = load_model_for_inference(
        checkpoint_path=config.checkpoint_path,
        in_features=10,
    )

    if config.data_path is None:
        from sklearn.datasets import load_diabetes

        bunch = load_diabetes(as_frame=True)
        features = pl.from_pandas(bunch.data)
    else:
        df = pl.read_csv(config.data_path)
        features = df.drop("target") if "target" in df.columns else df

    features_scaled = feature_scaler.transform(features)
    x = torch.tensor(features_scaled.to_numpy(), dtype=torch.float32)

    with torch.no_grad():
        preds_scaled = model(x).squeeze()

    if target_scaler.means and target_scaler.stds:
        target_col = next(iter(target_scaler.means))
        mean = target_scaler.means[target_col]
        std = target_scaler.stds[target_col]
        preds = preds_scaled * std + mean
    else:
        preds = preds_scaled

    result = pl.DataFrame({"prediction": preds.numpy()})

    output_path = Path(config.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.write_csv(str(output_path))

    logger.info(f"Saved {len(result)} predictions to {output_path}")
    return result


if __name__ == "__main__":
    from jsonargparse import CLI

    CLI(run_inference, as_positional=False)
{%- endif %}
