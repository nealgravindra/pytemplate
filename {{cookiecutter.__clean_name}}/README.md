# {{cookiecutter.project_name}}

{{cookiecutter.project_description}}

## Quick Start

```bash
make setup          # uv sync
source .venv/bin/activate
make pr             # format + lint + type + tests
```

## Make Targets

| Target | What it does |
|--------|-------------|
| `setup` | `uv sync` -- install all deps |
| `format` | Ruff format `./src` |
| `lint` | Ruff check + auto-fix `./src` |
| `type` | Ty typecheck `./src` |
| `tests` | Pytest with testmon (changed only) |
| `tests-all` | Full test suite |
| `pr` | format > lint > type > tests |
| `clean` | Nuke caches, `.pyc`, `__pycache__` |
{%- if cookiecutter.include_docs == 'y' %}
| `docs` | Build docs (mkdocs) |
| `serve` | Serve docs locally |
| `publish` | Deploy docs to GitHub Pages |
{%- endif %}
{%- if cookiecutter.include_ml == 'y' %}
| `train` | Train ElasticNet on diabetes data |
| `train-accelerate` | Train via Accelerate (FSDP2) |
| `inference` | Run inference from checkpoint |
| `automl` | AutoGluon tabular search |
| `report` | Render Jinja metrics report |
| `flow-dev` | Metaflow pipeline (local) |
| `flow-compute` | Metaflow pipeline (batch) |
{%- endif %}

## Project Layout

```
src/{{cookiecutter.__clean_slug}}/
    {{cookiecutter.__clean_slug}}.py   # app entrypoint
    logging.py                         # Loguru config (LOG_LEVEL env var)
{%- if cookiecutter.include_ml == 'y' %}
    conf.py          # Pydantic configs (Train/Inference/AutoML)
    data.py          # Polars loader, StandardScaler, DataModule
    model.py         # ElasticNetModel(nn.Module)
    train.py         # Accelerate training loop
    checkpoint.py    # save/load checkpoint + transforms
    inference.py     # load checkpoint, predict, write CSV
    automl.py        # AutoGluon TabularPredictor wrapper
    tracking.py      # W&B guard-pattern (no-op when off)
    report.py        # glob metrics.json, render Jinja report
    configs/         # YAML defaults (train, inference, automl, accelerate)
    flows/           # Metaflow DAGs (train_flow, automl_flow)
    templates/       # report.md.j2
{%- endif %}
```
{%- if cookiecutter.include_ml == 'y' %}

## ML Pipeline

### Workflow

```
make train             make automl
    |                      |
    v                      v
 [Accelerate]       [AutoGluon TabularPredictor]
    |                      |
    v                      v
 checkpoint-N/          predictor/
   model.safetensors      leaderboard
   transforms/            metrics.json
   metadata.json              |
    |                         |
    +----------+--------------+
               |
               v
          make report
               |
               v
        outputs/report.md
```

### Config System

All configs are Pydantic models in `conf.py`, with YAML defaults in `configs/`. Override any field via CLI:

```bash
# change lr + epochs
uv run python -m {{cookiecutter.__clean_slug}}.train \
  --config src/{{cookiecutter.__clean_slug}}/configs/train.yaml \
  --lr 0.01 --epochs 100

# enable wandb
uv run python -m {{cookiecutter.__clean_slug}}.train \
  --config src/{{cookiecutter.__clean_slug}}/configs/train.yaml \
  --use_wandb true
```

| Config | Key fields | Default |
|--------|-----------|---------|
| `TrainConfig` | `epochs`, `lr`, `batch_size`, `use_wandb` | 50 epochs, 1e-3, 32, off |
| `ModelConfig` | `alpha`, `l1_ratio` | 1.0, 0.5 (ElasticNet) |
| `DataConfig` | `data_path`, `val_split`, `seed` | sklearn diabetes, 0.2, 42 |
| `InferenceConfig` | `checkpoint_path`, `output_path` | -- (required), `outputs/predictions.csv` |
| `AutoMLConfig` | `preset`, `time_limit`, `label_column` | `medium_quality`, 60s, `target` |

### Distributed Training (FSDP2)

`configs/accelerate.yaml` ships with FSDP2 + bf16 defaults. No Python code changes needed:

```bash
# single GPU (default)
make train

# multi-GPU via accelerate
make train-accelerate

# edit configs/accelerate.yaml to change num_processes, sharding, etc.
```

### Metaflow Orchestration

```
TrainFlow:   start -> train -> evaluate -> report -> end
AutoMLFlow:  start -> automl -> report -> end
```

```bash
make flow-dev       # local
make flow-compute   # submitted (--with batch)
```
{%- endif %}

## Git + CI

```bash
# first push
git remote add origin git@github.com:{{cookiecutter.github_username}}/{{cookiecutter.repository_name}}.git
git branch -M main
git push -u origin main
```

Pre-commit hooks run ruff format + check on `src/` at every commit.
{%- if cookiecutter.include_docker == 'y' %}

## Docker

```bash
docker build --progress=plain -t {{cookiecutter.__clean_slug}} .
docker run --rm {{cookiecutter.__clean_slug}}
```
{%- endif %}
{%- if cookiecutter.pypi_deploy == 'y' %}

## PyPI

1. Create API token on [pypi.org](https://pypi.org/)
2. Add `PYPI_TOKEN` to repo secrets
3. Tag a release `*.*.*`
{%- endif %}
{%- if cookiecutter.include_docs == 'y' %}

## Docs

Built with [Portray](https://timothycrosley.github.io/portray/) scanning `src/`. Files prefixed `_` are excluded.

```bash
make docs     # build
make serve    # local preview
make publish  # deploy to GitHub Pages
```
{%- endif %}

## Stack

| Layer | Tool |
|-------|------|
| Package manager | [UV](https://docs.astral.sh/uv/) |
| Logging | [Loguru](https://github.com/Delgan/loguru) |
| Linting + format | [Ruff](https://docs.astral.sh/ruff/) |
| Type checking | [Ty](https://github.com/astral-sh/ty) |
| Testing | [Pytest](https://docs.pytest.org/) + [testmon](https://github.com/tarpas/pytest-testmon) |
{%- if cookiecutter.include_ml == 'y' %}
| Training | [PyTorch](https://pytorch.org/) + [Accelerate](https://huggingface.co/docs/accelerate) |
| Data | [Polars](https://pola.rs/) |
| Config | [Pydantic](https://docs.pydantic.dev/) + [jsonargparse](https://jsonargparse.readthedocs.io/) |
| AutoML | [AutoGluon Tabular](https://auto.gluon.ai/) |
| Tracking | [W&B](https://wandb.ai/) |
| Orchestration | [Metaflow](https://metaflow.org/) |
{%- endif %}

## License

{{cookiecutter.license}}
