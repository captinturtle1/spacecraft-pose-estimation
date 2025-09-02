import os, tempfile, time
import json
from pathlib import Path
import torch
import mlflow, mlflow.pytorch
from mlflow.tracking import MlflowClient
import pkgutil, sys
from mlflow.models import ModelSignature
from src.mlflow_utils import set_basic_tags, log_model_signature_and_example

from src import config
from src.model import KeypointMobileNetV2

TRACKING_URI = config.MLFLOW_TRACKING_URI
S3_ENDPOINT = f"{'https' if config.MINIO_USE_SSL else 'http'}://{config.MINIO_ENDPOINT}"
MODEL_NAME_REG = config.MODEL_NAME_REG

os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
os.environ["MLFLOW_S3_ENDPOINT_URL"] = S3_ENDPOINT
os.environ["AWS_ACCESS_KEY_ID"] = config.MINIO_ACCESS_KEY
os.environ["AWS_SECRET_ACCESS_KEY"] = config.MINIO_SECRET_KEY
os.environ["AWS_DEFAULT_REGION"] = config.MINIO_DEFAULT_REGION
os.environ["AWS_S3_ADDRESSING_STYLE"] = "path"
os.environ["AWS_EC2_METADATA_DISABLED"] = "true"

if config.MINIO_USE_SSL and not config.MINIO_VERIFY_SSL:
    os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"

mlflow.set_tracking_uri(TRACKING_URI)

weights_path = os.path.join(config.MODEL_OUTPUT_DIR, config.MODEL_NAME)
if not os.path.isfile(weights_path):
    raise FileNotFoundError(f"Model weights not found at {weights_path}")

device = torch.device("cpu")
model = KeypointMobileNetV2().to(device)
state = torch.load(weights_path, map_location=device)
model.load_state_dict(state)
model.eval()

mlflow_data = {}

client = MlflowClient()
with mlflow.start_run(run_name="register-existing-pth") as run:
    set_basic_tags()
    run_id = run.info.run_id
    exp_id = run.info.experiment_id
    print("Run UI:", f"{TRACKING_URI}/#/experiments/{exp_id}/runs/{run_id}")

    example = torch.randn(1, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH)
    signature = log_model_signature_and_example(model, example)

    mlflow.log_param("model_arch", "KeypointMobileNetV2")
    mlflow.log_param("image_size", f"{config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT}")
    mlflow.log_param("output_size", config.MODEL_OUTPUT_SIZE)

    mlflow.log_artifact(weights_path, artifact_path="checkpoints")

    with tempfile.TemporaryDirectory() as tmp:
        local_model_dir = os.path.join(tmp, "model")

        mlflow.pytorch.save_model(
            pytorch_model=model,
            path=local_model_dir,
            signature=signature,
            input_example=example.cpu().numpy(),
            pip_requirements=[
                f"torch=={torch.__version__}",
                "numpy==2.*",
                "mlflow==3.*",
            ],
            extra_pip_requirements=None,
        )
        mlflow.log_artifacts(local_model_dir, artifact_path="model")

    reqs = os.path.join("outputs", "mlflow", "requirements.txt")
    os.makedirs(os.path.dirname(reqs), exist_ok=True)
    with open(reqs, "w") as f:
        f.write(f"torch=={torch.__version__}\nmlflow\nnumpy\npillow\ntorchvision\n")
    mlflow.log_artifact(reqs, artifact_path="env")

    artifact_uri = mlflow.get_artifact_uri(
        artifact_path=f"checkpoints/{config.MODEL_NAME}"
    )
    print(f"Artifact uri: {artifact_uri}")

    mlflow_data = {"artifact_uri": artifact_uri}

project_root = Path.cwd()
output_file = project_root / "outputs" / "mlflow" / "mlflow_data.json"
output_file.parent.mkdir(parents=True, exist_ok=True)
with open(output_file, "w") as f:
    json.dump(mlflow_data, f, indent=4)

res = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=MODEL_NAME_REG)
version = res.version

for _ in range(60):
    mv = client.get_model_version(name=MODEL_NAME_REG, version=version)
    if mv.status == "READY":
        break
    time.sleep(1)

print("Model version status:", mv.status)
print("Model UI:", f"{TRACKING_URI}/#/models/{MODEL_NAME_REG}")
print("Version UI:", f"{TRACKING_URI}/#/models/{MODEL_NAME_REG}/versions/{version}")
