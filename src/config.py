import os
from urllib.parse import urlparse


def env_str(name, default=None):
    return os.getenv(name, default)


def env_bool(name, default=False):
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def normalize_minio_endpoint(ep):
    """
    MinIO SDK wants host[:port] without scheme or path.
    """
    if not ep:
        return ep
    if ep.startswith("http://") or ep.startswith("https://"):
        u = urlparse(ep)
        host = u.netloc or u.path
        return host.rstrip("/")
    return ep.rstrip("/")


MLFLOW_TRACKING_URI = env_str("MLFLOW_TRACKING_URI")
MINIO_ENDPOINT = normalize_minio_endpoint(env_str("MINIO_ENDPOINT"))
MINIO_ACCESS_KEY = env_str("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = env_str("MINIO_SECRET_KEY")

MINIO_USE_SSL = env_bool("MINIO_USE_SSL", True)
MINIO_VERIFY_SSL = env_bool("MINIO_VERIFY_SSL", False)
MINIO_DEFAULT_REGION = env_str("MINIO_DEFAULT_REGION", "us-east-1")

PIPELINE_ID = os.getenv("CI_PIPELINE_ID", 1337)

BUCKET_NAME = "spacecraft-pose-estimation-smol"
BRONZE_LAYER_PATH = "bronze/"
IMAGE_DIR_NAME = "images"
LABEL_DIR_NAME = "labels"
LOCAL_DATA_PATH = "data/bronze"

DATA_SUBSET_FRACTION = 1.0
MODEL_OUTPUT_SIZE = 7
IMAGE_WIDTH = 256
IMAGE_HEIGHT = 256
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 16

MODEL_OUTPUT_DIR = "outputs/models/"
MODEL_NAME = "pose_mobilenetv2.pth"
MODEL_NAME_REG = "spacecraft-pose-estimation"
