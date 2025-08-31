from typing import NamedTuple
from kfp.v2 import dsl
from kfp.v2.compiler import Compiler
from kfp.kubernetes import V1EnvVar, V1SecretKeySelector


@dsl.component(base_image="python:3.8")
def train_model_component(
    image_name: str,
    model_name: str,
) -> NamedTuple("Outputs", [("model_directory", dsl.Artifact)]):
    """A component that runs the training script in the specified container."""
    return dsl.ContainerSpec(
        image=image_name,
        command=["./entrypoint.sh"],
        args=[
            "train",
            "--output-path",
            dsl.outputPath("model_directory"),
            "--model-name",
            model_name,
        ],
    )


@dsl.component(base_image="python:3.8")
def evaluate_model_component(
    image_name: str, model_name: str, model_directory: dsl.Input[dsl.Artifact]
):
    """A component that runs the evaluation script in the specified container."""
    return dsl.ContainerSpec(
        image=image_name,
        command=["./entrypoint.sh"],
        args=[
            "eval",
            "--model-path",
            dsl.inputPath("model_directory"),
            "--model-name",
            model_name,
        ],
    )


@dsl.pipeline(
    name="Pose Estimation Training Pipeline",
    description="Trains and evaluates a pose estimation model.",
)
def pose_estimation_pipeline(image_name: str, model_name: str = "pose_mobilenetv2.pth"):
    minio_secret = "minio-credentials"
    minio_endpoint = (
        "ad56f6f523f5745d7b511c7c61b8f5d3-827679477.us-west-2.elb.amazonaws.com:9000"
    )

    train_task = train_model_component(image_name=image_name, model_name=model_name)

    eval_task = evaluate_model_component(
        image_name=image_name,
        model_name=model_name,
        model_directory=train_task.outputs["model_directory"],
    )

    for task in [train_task, eval_task]:
        task.container.add_env_variable(
            V1EnvVar(name="MINIO_ENDPOINT_URL", value=minio_endpoint)
        ).add_env_variable(
            V1EnvVar(
                name="AWS_ACCESS_KEY_ID",
                value_from=V1SecretKeySelector(
                    name=minio_secret, key="MINIO_ACCESS_KEY"
                ),
            )
        ).add_env_variable(
            V1EnvVar(
                name="AWS_SECRET_ACCESS_KEY",
                value_from=V1SecretKeySelector(
                    name=minio_secret, key="MINIO_SECRET_KEY"
                ),
            )
        )


if __name__ == "__main__":
    Compiler().compile(
        pipeline_func=pose_estimation_pipeline,
        package_path="pose_estimation_pipeline.yaml",
    )
