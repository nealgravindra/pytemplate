"""Training loop with Accelerate for distributed training."""
{%- if cookiecutter.include_ml == 'y' %}

from __future__ import annotations

from pathlib import Path

import torch
from accelerate import Accelerator
from torch import nn

from {{ cookiecutter.__clean_slug }}.checkpoint import load_checkpoint, save_checkpoint
from {{ cookiecutter.__clean_slug }}.conf import TrainConfig
from {{ cookiecutter.__clean_slug }}.data import DataModule
from {{ cookiecutter.__clean_slug }}.logging import logger
from {{ cookiecutter.__clean_slug }}.model import ElasticNetModel
from {{ cookiecutter.__clean_slug }}.tracking import finish_tracking, init_tracking, log_metrics


def train(config: TrainConfig) -> dict[str, float]:
    """Run training loop.

    Args:
        config: Training configuration.

    Returns:
        Dictionary of final metrics.
    """
    accelerator = Accelerator()
    logger.info(f"Training on {accelerator.device}")

    init_tracking(config.project_name, config.model_dump(), enabled=config.use_wandb)

    data_module = DataModule(config.data)
    train_dl, val_dl = data_module.setup()

    model = ElasticNetModel(in_features=train_dl.dataset.tensors[0].shape[1], config=config.model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.MSELoss()

    model, optimizer, train_dl, val_dl = accelerator.prepare(model, optimizer, train_dl, val_dl)

    start_epoch = 0
    if config.resume_from:
        meta = load_checkpoint(accelerator, config.resume_from)
        start_epoch = meta.get("epoch", 0) + 1
        logger.info(f"Resumed from epoch {start_epoch}")

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    final_metrics = {}
    for epoch in range(start_epoch, config.epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch_x, batch_y in train_dl:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y) + model.regularization_loss()
            accelerator.backward(loss)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        avg_train_loss = total_loss / max(n_batches, 1)

        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch_x, batch_y in val_dl:
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                val_loss += loss.item()
                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)

        final_metrics = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
        }

        log_metrics(final_metrics, step=epoch)
        logger.info(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")

        save_checkpoint(accelerator, config.output_dir, epoch, final_metrics, data_module)

    finish_tracking()
    return final_metrics


if __name__ == "__main__":
    from jsonargparse import CLI

    CLI(train, as_positional=False)
{%- endif %}
