# .PHONY tells Make that these are commands, not files
.PHONY: help setup format lint type tests tests-all docs serve publish clean
{%- if cookiecutter.include_ml == 'y' %}
.PHONY: train train-accelerate inference automl report flow-dev flow-compute
{%- endif %}

# Default target: Run 'make' or 'make help' to see this menu
help:
	@echo "Usage: make [target]"
	@echo ""
	@echo "  setup      Install dependencies (prod + dev) and project in editable mode"
	@echo "  format     Format code using ruff"
	@echo "  lint       Lint code using ruff (with auto-fix)"
	@echo "  type       Typecheck code using ty"
	@echo "  tests      Run ONLY tests affected by recent code changes (testmon)"
	@echo "  tests-all  Run ALL tests"
	@echo "  pr         Run format, lint, type, and INCREMENTAL tests"
	@echo "  docs       Build documentation using mkdocs"
	@echo "  serve      Serve documentation locally"
	@echo "  publish    Publish documentation to GitHub Pages"
	@echo "  clean      Remove cache files (.testmondata, .ruff_cache, etc.)"
{%- if cookiecutter.include_ml == 'y' %}
	@echo ""
	@echo "ML Pipeline:"
	@echo "  train            Train model on diabetes dataset"
	@echo "  train-accelerate Train with accelerate (distributed/FSDP)"
	@echo "  inference        Run inference with saved checkpoint"
	@echo "  automl           Run AutoGluon AutoML"
	@echo "  report           Generate training report"
	@echo "  flow-dev         Run Metaflow training pipeline (local)"
	@echo "  flow-compute     Run Metaflow training pipeline (batch)"
{%- endif %}

setup:
	uv sync

format:
	uv run ruff format ./src

lint:
	uv run ruff check --fix ./src

type:
	uv run ty check ./src

tests:
	uv run pytest --testmon

tests-all:
	uv run pytest --color=yes tests

pr: format lint type tests

docs:
	uv run mkdocs build

serve:
	uv run mkdocs serve

publish:
	uv run mkdocs gh-deploy

{%- if cookiecutter.include_ml == 'y' %}

train:
	uv run python -m {{cookiecutter.__clean_slug}}.train --config src/{{cookiecutter.__clean_slug}}/configs/train.yaml

train-accelerate:
	uv run accelerate launch --config_file src/{{cookiecutter.__clean_slug}}/configs/accelerate.yaml -m {{cookiecutter.__clean_slug}}.train --config src/{{cookiecutter.__clean_slug}}/configs/train.yaml

inference:
	uv run python -m {{cookiecutter.__clean_slug}}.inference --config src/{{cookiecutter.__clean_slug}}/configs/inference.yaml

automl:
	uv run python -m {{cookiecutter.__clean_slug}}.automl --config src/{{cookiecutter.__clean_slug}}/configs/automl.yaml

report:
	uv run python -m {{cookiecutter.__clean_slug}}.report

flow-dev:
	uv run python src/{{cookiecutter.__clean_slug}}/flows/train_flow.py run

flow-compute:
	uv run python src/{{cookiecutter.__clean_slug}}/flows/train_flow.py run --with batch
{%- endif %}

# Cleanup is essential for ML projects to clear stale caches
clean:
	rm -rf .pytest_cache .ruff_cache .testmondata site/
{%- if cookiecutter.include_ml == 'y' %}
	rm -rf outputs/ wandb/ AutogluonModels/ .metaflow/
{%- endif %}
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -delete