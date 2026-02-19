"""Data loading, transforms, and DataModule for ML pipeline."""
{%- if cookiecutter.include_ml == 'y' %}

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, runtime_checkable

import polars as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from {{ cookiecutter.__clean_slug }}.conf import DataConfig


@runtime_checkable
class Transform(Protocol):
    """Protocol for data transforms that can be fit, applied, saved, and loaded."""

    def fit(self, data: pl.DataFrame) -> None: ...
    def transform(self, data: pl.DataFrame) -> pl.DataFrame: ...
    def save(self, path: str | Path) -> None: ...
    def load(self, path: str | Path) -> None: ...


class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance."""

    def __init__(self) -> None:
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}

    def fit(self, data: pl.DataFrame) -> None:
        """Compute mean and std for each numeric column."""
        for col in data.columns:
            self.means[col] = data[col].mean()
            std = data[col].std()
            self.stds[col] = std if std > 0 else 1.0

    def transform(self, data: pl.DataFrame) -> pl.DataFrame:
        """Apply standardization."""
        exprs = []
        for col in data.columns:
            if col in self.means:
                exprs.append(((pl.col(col) - self.means[col]) / self.stds[col]).alias(col))
            else:
                exprs.append(pl.col(col))
        return data.select(exprs)

    def save(self, path: str | Path) -> None:
        """Save scaler parameters to JSON."""
        Path(path).write_text(json.dumps({"means": self.means, "stds": self.stds}))

    def load(self, path: str | Path) -> None:
        """Load scaler parameters from JSON."""
        params = json.loads(Path(path).read_text())
        self.means = params["means"]
        self.stds = params["stds"]


class DataModule:
    """Loads data, applies transforms, and creates DataLoaders."""

    def __init__(self, config: DataConfig) -> None:
        self.config = config
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self._features: pl.DataFrame | None = None
        self._target: pl.DataFrame | None = None

    def load_data(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Load features and target from sklearn diabetes dataset or CSV."""
        if self.config.data_path is None:
            from sklearn.datasets import load_diabetes

            bunch = load_diabetes(as_frame=True)
            features = pl.from_pandas(bunch.data)
            target = pl.from_pandas(bunch.target.to_frame(name="target"))
        else:
            df = pl.read_csv(self.config.data_path)
            target = df.select("target")
            features = df.drop("target")
        self._features = features
        self._target = target
        return features, target

    def setup(self) -> tuple[DataLoader, DataLoader]:
        """Load data, fit transforms, and create train/val DataLoaders."""
        features, target = self.load_data()

        n = len(features)
        split = int(n * (1 - self.config.val_split))

        generator = torch.Generator().manual_seed(self.config.seed)
        indices = torch.randperm(n, generator=generator).tolist()
        train_idx, val_idx = indices[:split], indices[split:]

        train_features = features[train_idx]
        val_features = features[val_idx]
        train_target = target[train_idx]
        val_target = target[val_idx]

        self.feature_scaler.fit(train_features)
        self.target_scaler.fit(train_target)

        train_features = self.feature_scaler.transform(train_features)
        val_features = self.feature_scaler.transform(val_features)
        train_target = self.target_scaler.transform(train_target)
        val_target = self.target_scaler.transform(val_target)

        train_x = torch.tensor(train_features.to_numpy(), dtype=torch.float32)
        train_y = torch.tensor(train_target.to_numpy(), dtype=torch.float32)
        val_x = torch.tensor(val_features.to_numpy(), dtype=torch.float32)
        val_y = torch.tensor(val_target.to_numpy(), dtype=torch.float32)

        train_ds = TensorDataset(train_x, train_y)
        val_ds = TensorDataset(val_x, val_y)

        train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=32, shuffle=False)

        return train_dl, val_dl

    def save_transforms(self, path: str | Path) -> None:
        """Save feature and target scalers."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.feature_scaler.save(path / "feature_scaler.json")
        self.target_scaler.save(path / "target_scaler.json")

    def load_transforms(self, path: str | Path) -> None:
        """Load feature and target scalers."""
        path = Path(path)
        self.feature_scaler.load(path / "feature_scaler.json")
        self.target_scaler.load(path / "target_scaler.json")
{%- endif %}
