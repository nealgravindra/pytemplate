"""Metaflow training pipeline: start -> train -> evaluate -> report -> end."""
{%- if cookiecutter.include_ml == 'y' %}

from metaflow import FlowSpec, Parameter, step


class TrainFlow(FlowSpec):
    """End-to-end training pipeline."""

    config_path = Parameter("config-path", default="src/{{ cookiecutter.__clean_slug }}/configs/train.yaml")

    @step
    def start(self):
        """Load configuration."""
        from {{ cookiecutter.__clean_slug }}.conf import TrainConfig, load_config_from_yaml

        self.config = load_config_from_yaml(TrainConfig, self.config_path)
        self.next(self.train)

    @step
    def train(self):
        """Run training loop."""
        from {{ cookiecutter.__clean_slug }}.train import train

        self.metrics = train(self.config)
        self.next(self.evaluate)

    @step
    def evaluate(self):
        """Run inference on validation data."""
        from {{ cookiecutter.__clean_slug }}.conf import InferenceConfig
        from {{ cookiecutter.__clean_slug }}.inference import run_inference

        last_epoch = self.config.epochs - 1
        checkpoint_path = f"{self.config.output_dir}/checkpoint-{last_epoch}"

        inference_config = InferenceConfig(
            checkpoint_path=checkpoint_path,
            output_path=f"{self.config.output_dir}/predictions.csv",
        )
        run_inference(inference_config)
        self.next(self.report)

    @step
    def report(self):
        """Generate training report."""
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
    TrainFlow()
{%- endif %}
