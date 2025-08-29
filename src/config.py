MINIO_ENDPOINT = "localhost:9000"
MINIO_ACCESS_KEY = "minioadmin"
MINIO_SECRET_KEY = "minioadmin123"
MINIO_USE_SSL = True
MINIO_VERIFY_SSL = False

BUCKET_NAME = "spacecraft-pose-estimation"
BRONZE_LAYER_PATH = "bronze/"
IMAGE_DIR_NAME = "images"
LABEL_DIR_NAME = "labels"
LOCAL_DATA_PATH = "data/bronze"

DATA_SUBSET_FRACTION = 0.1

MODEL_OUTPUT_SIZE = 7
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128

BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 3

MODEL_OUTPUT_DIR = "outputs/models/"
MODEL_NAME = "pose_mobilenetv2.pth"
