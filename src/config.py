import os

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://a5763c7a553e04dceba2cf87be224907-302231980.us-west-2.elb.amazonaws.com:5000",
)

MINIO_ENDPOINT = os.getenv(
    "MINIO_ENDPOINT_URL",
    "ad56f6f523f5745d7b511c7c61b8f5d3-827679477.us-west-2.elb.amazonaws.com:9000",
)
MINIO_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
MINIO_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin123")
MINIO_USE_SSL = os.getenv("MINIO_USE_SSL", "True").lower() in ("true", "1", "t")
MINIO_VERIFY_SSL = os.getenv("MINIO_VERIFY_SSL", "False").lower() in ("true", "1", "t")
MINIO_DEFAULT_REGION = "us-east-1"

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
EPOCHS = 3

MODEL_OUTPUT_DIR = "outputs/models/"
MODEL_NAME = "pose_mobilenetv2.pth"
MODEL_NAME_REG = "spacecraft-pose-estimation"
