import kfp
from kfp.v2 import dsl
from kfp.v2.dsl import component, pipeline, Input, Output, Model, Metrics
from kfp.v2.compiler import Compiler


def create_component_from_command(name: str, command: list):
    """Creates a Kubeflow component from a command for the project's Docker image."""

    @component(base_image="your-registry/your-image:latest")
    def command_component(
        model_artifact: Output[Model],
        model_metrics: Output[Metrics],
    ):
        print(f"Executing command: {command}")

    command_component.__name__ = name
    return command_component


@pipeline(
    name="Model Training and Deployment Pipeline",
    description="Trains, evaluates, and deploys a model using KServe.",
)
def ml_pipeline(
    image_tag: str,
    minio_endpoint: str,
    minio_access_key: str,
    minio_secret_key: str,
    mlflow_tracking_uri: str,
    model_name: str = "my-model",
):
    train_op = dsl.ContainerSpec(
        image=f"your-registry/your-image:{image_tag}",
        command=["./entrypoint.sh"],
        args=[
            "train",
            "--model-output-path",
            dsl.OutputPath("model"),
            "--metrics-output-path",
            dsl.OutputPath("metrics"),
        ],
    )

    eval_op = dsl.ContainerSpec(
        image=f"your-registry/your-image:{image_tag}",
        command=["./entrypoint.sh"],
        args=[
            "eval",
            "--model-input-path",
            train_op.outputs["model"],
        ],
    )


if __name__ == "__main__":
    Compiler().compile(pipeline_func=ml_pipeline, package_path="ml_pipeline.yaml")
