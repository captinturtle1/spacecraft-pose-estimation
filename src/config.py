import os

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT_URL")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")

MINIO_USE_SSL = "True"
MINIO_VERIFY_SSL = "False"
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
