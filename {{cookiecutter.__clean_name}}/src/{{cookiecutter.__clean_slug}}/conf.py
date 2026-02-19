"""Configuration models for ML pipeline."""
{%- if cookiecutter.include_ml == 'y' %}

from pathlib import Path

from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """Data loading and splitting configuration."""

    data_path: str | None = Field(default=None, description="Path to data file. None uses sklearn diabetes.")
    val_split: float = Field(default=0.2, description="Validation split ratio.")
    seed: int = Field(default=42, description="Random seed for reproducibility.")


class ModelConfig(BaseModel):
    """ElasticNet model configuration."""

    alpha: float = Field(default=1.0, description="Regularization strength.")
    l1_ratio: float = Field(default=0.5, description="L1 vs L2 mix (0=Ridge, 1=Lasso).")


class TrainConfig(BaseModel):
    """Training configuration."""

    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    epochs: int = Field(default=50, description="Number of training epochs.")
    lr: float = Field(default=1e-3, description="Learning rate.")
    batch_size: int = Field(default=32, description="Batch size.")
    output_dir: str = Field(default="outputs/train", description="Output directory.")
    resume_from: str | None = Field(default=None, description="Checkpoint path to resume from.")
    use_wandb: bool = Field(default=False, description="Enable W&B tracking.")
    project_name: str = Field(default="{{ cookiecutter.project_name }}", description="W&B project name.")


class InferenceConfig(BaseModel):
    """Inference configuration."""

    checkpoint_path: str = Field(description="Path to model checkpoint.")
    data_path: str | None = Field(default=None, description="Path to input data. None uses sklearn diabetes.")
    output_path: str = Field(default="outputs/predictions.csv", description="Output predictions path.")
    batch_size: int = Field(default=64, description="Batch size for inference.")


class AutoMLConfig(BaseModel):
    """AutoGluon AutoML configuration."""

    data: DataConfig = Field(default_factory=DataConfig)
    label_column: str = Field(default="target", description="Name of the target column.")
    preset: str = Field(default="medium_quality", description="AutoGluon preset.")
    time_limit: int = Field(default=60, description="Time limit in seconds.")
    output_dir: str = Field(default="outputs/automl", description="Output directory.")


def load_config_from_yaml(config_cls: type[BaseModel], path: str | Path) -> BaseModel:
    """Load a config from a YAML file.

    Args:
        config_cls: The Pydantic config class.
        path: Path to the YAML file.

    Returns:
        An instance of config_cls populated from the YAML.
    """
    import yaml

    with Path(path).open() as f:
        data = yaml.safe_load(f)
    return config_cls.model_validate(data or {})
{%- endif %}
