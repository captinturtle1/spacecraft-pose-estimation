import os, tempfile, time
import torch
import mlflow, mlflow.pytorch
from mlflow.tracking import MlflowClient

from src import config
from src.model import KeypointMobileNetV2

TRACKING_URI = (
    "http://a5763c7a553e04dceba2cf87be224907-302231980.us-west-2.elb.amazonaws.com:5000"
)
S3_ENDPOINT = f"{'https' if config.MINIO_USE_SSL else 'http'}://{config.MINIO_ENDPOINT}"
MODEL_NAME_REG = "spacecraft-pose-estimation"

os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
os.environ["MLFLOW_S3_ENDPOINT_URL"] = S3_ENDPOINT
os.environ["AWS_ACCESS_KEY_ID"] = config.MINIO_ACCESS_KEY
os.environ["AWS_SECRET_ACCESS_KEY"] = config.MINIO_SECRET_KEY
os.environ["AWS_DEFAULT_REGION"] = "us-east-1"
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

client = MlflowClient()
with mlflow.start_run(run_name="register-existing-pth") as run:
    run_id = run.info.run_id
    exp_id = run.info.experiment_id
    print("Run UI:", f"{TRACKING_URI}/#/experiments/{exp_id}/runs/{run_id}")

    mlflow.log_param("model_arch", "KeypointMobileNetV2")
    mlflow.log_param("image_size", f"{config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT}")
    mlflow.log_param("output_size", config.MODEL_OUTPUT_SIZE)

    mlflow.log_artifact(weights_path, artifact_path="checkpoints")

    with tempfile.TemporaryDirectory() as tmp:
        local_model_dir = os.path.join(tmp, "model")

        mlflow.pytorch.save_model(
            pytorch_model=model,
            path=local_model_dir,
            code_paths=["src"],
        )
        mlflow.log_artifacts(local_model_dir, artifact_path="model")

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
