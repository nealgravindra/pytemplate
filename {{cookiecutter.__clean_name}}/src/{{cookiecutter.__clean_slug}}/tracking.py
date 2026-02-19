"""W&B tracking with guard pattern (no-op when disabled)."""
{%- if cookiecutter.include_ml == 'y' %}

from __future__ import annotations

from typing import Any

_active = False


def init_tracking(project: str, config: dict[str, Any] | None = None, *, enabled: bool = True) -> None:
    """Initialize W&B tracking if enabled."""
    global _active  # noqa: PLW0603
    if not enabled:
        _active = False
        return
    import wandb

    wandb.init(project=project, config=config)
    _active = True


def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    """Log metrics to W&B if active."""
    if not _active:
        return
    import wandb

    wandb.log(metrics, step=step)


def finish_tracking() -> None:
    """Finish W&B run if active."""
    global _active  # noqa: PLW0603
    if not _active:
        return
    import wandb

    wandb.finish()
    _active = False
{%- endif %}
