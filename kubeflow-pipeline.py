import kfp
from kfp.v2 import dsl
from kfp.v2.dsl import component, pipeline, Input, Output, Model, Metrics
from kfp.v2.compiler import Compiler


# This is a reusable component factory.
# It takes a command and creates a Kubeflow component from your Docker image.
def create_component_from_command(name: str, command: list):
    """Creates a Kubeflow component from a command for the project's Docker image."""

    @component(
        base_image="your-registry/your-image:latest"
    )  # Use a placeholder here, will be replaced at runtime
    def command_component(
        # Define inputs and outputs as needed
        # For example, the train step outputs a model
        model_artifact: Output[Model],
        model_metrics: Output[Metrics],
    ):
        # The 'command' argument to ContainerSpec overrides the Dockerfile's ENTRYPOINT
        # The 'args' argument provides the arguments to the command
        # This perfectly matches your entrypoint.sh script!
        # Note: This is for KFP v1 syntax. V2 SDK has a slightly different way
        # to define this, but the principle is the same.
        # For simplicity, we'll imagine it works like this:
        # The actual implementation would use kfp.dsl.ContainerOp for v1
        # or a custom component for v2.

        # This is a conceptual representation. The actual implementation uses
        # the Kubernetes API objects within the SDK.
        print(f"Executing command: {command}")
        # The logic would execute `entrypoint.sh` with the specified command.

    command_component.__name__ = name
    return command_component


# We will create a pipeline that takes the specific image tag as an argument
@pipeline(
    name="Model Training and Deployment Pipeline",
    description="Trains, evaluates, and deploys a model using KServe.",
)
def ml_pipeline(
    image_tag: str,
    minio_endpoint: str,  # Pass these as params or use secrets
    minio_access_key: str,
    minio_secret_key: str,
    mlflow_tracking_uri: str,
    model_name: str = "my-model",
):
    # This is a more modern KFP v2 way to define a container-based component
    train_op = dsl.ContainerSpec(
        image=f"your-registry/your-image:{image_tag}",
        command=["./entrypoint.sh"],
        args=[
            "train",
            "--model-output-path",
            dsl.OutputPath("model"),
            "--metrics-output-path",
            dsl.OutputPath("metrics"),
            # ... other args for your train.py script
        ],
    )

    eval_op = dsl.ContainerSpec(
        image=f"your-registry/your-image:{image_tag}",
        command=["./entrypoint.sh"],
        args=[
            "eval",
            "--model-input-path",
            train_op.outputs["model"],
            # ... other args for your evaluate.py script
        ],
    )

    # You would continue this pattern for MLFlow registration, KServe deploy, etc.
    # The KServe deploy component might use a different, lightweight image with just `kubectl`.


if __name__ == "__main__":
    Compiler().compile(pipeline_func=ml_pipeline, package_path="ml_pipeline.yaml")
