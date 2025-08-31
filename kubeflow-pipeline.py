from typing import NamedTuple
from kfp import dsl, compiler
from kfp.kubernetes import use_secret_as_env


@dsl.component(base_image="python:3.9")
def train_model_component(
    image_name: str,
    model_name: str,
) -> NamedTuple("Outputs", [("model_directory", dsl.Artifact)]):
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


@dsl.component(base_image="python:3.9")
def evaluate_model_component(
    image_name: str, model_name: str, model_directory: dsl.Input[dsl.Artifact]
):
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
        task.set_env_variable(name="MINIO_ENDPOINT_URL", value=minio_endpoint)

        use_secret_as_env(
            task=task,
            secret_name="minio-credentials",
            secret_key_to_env_name={
                "MINIO_ACCESS_KEY": "AWS_ACCESS_KEY_ID",
                "MINIO_SECRET_KEY": "AWS_SECRET_ACCESS_KEY",
            },
        )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=pose_estimation_pipeline,
        package_path="pose_estimation_pipeline.yaml",
    )
