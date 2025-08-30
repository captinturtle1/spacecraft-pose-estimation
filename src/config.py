MINIO_ENDPOINT = (
    "ad56f6f523f5745d7b511c7c61b8f5d3-827679477.us-west-2.elb.amazonaws.com:9000"
)
MINIO_ACCESS_KEY = "minioadmin"
MINIO_SECRET_KEY = "minioadmin123"
MINIO_USE_SSL = True
MINIO_VERIFY_SSL = False

BUCKET_NAME = "spacecraft-pose-estimation-smol"
BRONZE_LAYER_PATH = "bronze/"
IMAGE_DIR_NAME = "images"
LABEL_DIR_NAME = "labels"
LOCAL_DATA_PATH = "data/bronze"

DATA_SUBSET_FRACTION = 1

MODEL_OUTPUT_SIZE = 7
IMAGE_WIDTH = 256
IMAGE_HEIGHT = 256

BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 3

MODEL_OUTPUT_DIR = "outputs/models/"
MODEL_NAME = "pose_mobilenetv2.pth"
