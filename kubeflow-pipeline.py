import kfp
from kfp.v2 import dsl
from kfp.v2.compiler import Compiler


@dsl.pipeline(
    name="Pose Estimation Training Pipeline",
    description="Trains and evaluates a pose estimation model.",
)
def pose_estimation_pipeline(image_name: str, model_name: str = "pose_mobilenetv2.pth"):
    minio_secret = "minio-credentials"
    minio_endpoint = (
        "ad56f6f523f5745d7b511c7c61b8f5d3-827679477.us-west-2.elb.amazonaws.com:9000"
    )

    train_task = dsl.ContainerOp(
        name="train-model",
        image=image_name,
        command=["./entrypoint.sh"],
        arguments=[
            "train",
            "--output-path",
            dsl.OutputPath("model_directory"),
            "--model-name",
            model_name,
        ],
    )
    train_task.container.add_env_variable(
        kfp.dsl.V1EnvVar(name="MINIO_ENDPOINT_URL", value=minio_endpoint)
    ).add_env_variable(
        kfp.dsl.V1EnvVar(
            name="AWS_ACCESS_KEY_ID",
            value_from=kfp.dsl.V1SecretKeySelector(
                name=minio_secret, key="MINIO_ACCESS_KEY"
            ),
        )
    ).add_env_variable(
        kfp.dsl.V1EnvVar(
            name="AWS_SECRET_ACCESS_KEY",
            value_from=kfp.dsl.V1SecretKeySelector(
                name=minio_secret, key="MINIO_SECRET_KEY"
            ),
        )
    )

    eval_task = dsl.ContainerOp(
        name="evaluate-model",
        image=image_name,
        command=["./entrypoint.sh"],
        arguments=[
            "eval",
            "--model-path",
            dsl.InputPath("model_directory"),
            "--model-name",
            model_name,
        ],
    )
    eval_task.container.add_env_variable(
        kfp.dsl.V1EnvVar(name="MINIO_ENDPOINT_URL", value=minio_endpoint)
    ).add_env_variable(
        kfp.dsl.V1EnvVar(
            name="AWS_ACCESS_KEY_ID",
            value_from=kfp.dsl.V1SecretKeySelector(
                name=minio_secret, key="MINIO_ACCESS_KEY"
            ),
        )
    ).add_env_variable(
        kfp.dsl.V1EnvVar(
            name="AWS_SECRET_ACCESS_KEY",
            value_from=kfp.dsl.V1SecretKeySelector(
                name=minio_secret, key="MINIO_SECRET_KEY"
            ),
        )
    )

    eval_task.after(train_task)


if __name__ == "__main__":
    Compiler().compile(
        pipeline_func=pose_estimation_pipeline,
        package_path="pose_estimation_pipeline.yaml",
    )
