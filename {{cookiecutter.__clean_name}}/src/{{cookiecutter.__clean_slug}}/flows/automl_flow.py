"""Metaflow AutoML pipeline: start -> automl -> report -> end."""
{%- if cookiecutter.include_ml == 'y' %}

from metaflow import FlowSpec, Parameter, step


class AutoMLFlow(FlowSpec):
    """AutoGluon AutoML pipeline."""

    config_path = Parameter("config-path", default="src/{{ cookiecutter.__clean_slug }}/configs/automl.yaml")

    @step
    def start(self):
        """Load configuration."""
        from {{ cookiecutter.__clean_slug }}.conf import AutoMLConfig, load_config_from_yaml

        self.config = load_config_from_yaml(AutoMLConfig, self.config_path)
        self.next(self.automl)

    @step
    def automl(self):
        """Run AutoGluon."""
        from {{ cookiecutter.__clean_slug }}.automl import run_automl

        self.metrics = run_automl(self.config)
        self.next(self.report)

    @step
    def report(self):
        """Generate report."""
        from {{ cookiecutter.__clean_slug }}.report import render_report

        render_report(
            outputs_dir=self.config.output_dir,
            output_path=f"{self.config.output_dir}/report.md",
            config_path=self.config_path,
        )
        self.next(self.end)

    @step
    def end(self):
        """Pipeline complete."""


if __name__ == "__main__":
    AutoMLFlow()
{%- endif %}
