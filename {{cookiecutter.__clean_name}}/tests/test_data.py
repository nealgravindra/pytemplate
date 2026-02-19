{%- if cookiecutter.include_ml == 'y' %}
"""Tests for data loading and transforms."""

import polars as pl

from {{ cookiecutter.__clean_slug }}.conf import DataConfig
from {{ cookiecutter.__clean_slug }}.data import DataModule, StandardScaler


def test_standard_scaler_fit_transform():
    """StandardScaler centers and scales data."""
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [10.0, 20.0, 30.0, 40.0, 50.0]})
    scaler = StandardScaler()
    scaler.fit(df)
    transformed = scaler.transform(df)

    assert abs(transformed["a"].mean()) < 1e-6
    assert abs(transformed["b"].mean()) < 1e-6


def test_standard_scaler_save_load(tmp_path):
    """StandardScaler round-trips through JSON."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
    scaler = StandardScaler()
    scaler.fit(df)

    path = tmp_path / "scaler.json"
    scaler.save(path)

    loaded = StandardScaler()
    loaded.load(path)

    assert scaler.means == loaded.means
    assert scaler.stds == loaded.stds

    original = scaler.transform(df)
    restored = loaded.transform(df)
    assert original.frame_equal(restored)


def test_data_module_setup():
    """DataModule creates train and val DataLoaders."""
    config = DataConfig(val_split=0.2, seed=42)
    dm = DataModule(config)
    train_dl, val_dl = dm.setup()

    assert len(train_dl.dataset) > 0
    assert len(val_dl.dataset) > 0
    assert len(train_dl.dataset) > len(val_dl.dataset)


def test_data_module_save_load_transforms(tmp_path):
    """DataModule transforms round-trip through save/load."""
    config = DataConfig(val_split=0.2, seed=42)
    dm = DataModule(config)
    dm.setup()

    dm.save_transforms(tmp_path / "transforms")

    dm2 = DataModule(config)
    dm2.load_transforms(tmp_path / "transforms")

    assert dm.feature_scaler.means == dm2.feature_scaler.means
    assert dm.target_scaler.means == dm2.target_scaler.means
{%- endif %}
