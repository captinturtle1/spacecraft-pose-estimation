import os
import json
from minio import Minio
from minio.error import InvalidResponseError
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import logging
import urllib3
import ssl

from src import config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def get_minio_client():
    """Initializes and returns a MinIO client, optionally bypassing SSL verification."""
    http_client = None
    if config.MINIO_USE_SSL and not config.MINIO_VERIFY_SSL:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        http_client = urllib3.PoolManager(cert_reqs="CERT_NONE")

    try:
        client = Minio(
            config.MINIO_ENDPOINT,
            access_key=config.MINIO_ACCESS_KEY,
            secret_key=config.MINIO_SECRET_KEY,
            secure=config.MINIO_USE_SSL,
            http_client=http_client,
        )
        logging.info("MinIO client initialized successfully.")
        return client
    except Exception as e:
        logging.error(f"Failed to initialize MinIO client: {e}")
        raise


def sync_data_from_minio():
    """
    Downloads images and labels from MinIO to a local cache if they don't already exist.
    Returns lists of local paths for images and labels.
    """
    client = get_minio_client()

    try:
        if not client.bucket_exists(config.BUCKET_NAME):
            logging.error(f"Bucket '{config.BUCKET_NAME}' does not exist.")
            return [], []
    except InvalidResponseError as err:
        if "Client sent an HTTP request to an HTTPS server" in str(err):
            logging.error(
                "Connection failed: The client is using HTTP but the MinIO server expects HTTPS."
            )
            logging.error(
                "FIX: Please set 'MINIO_USE_SSL = True' in your src/config.py file."
            )
        else:
            logging.error(f"An unexpected MinIO response error occurred: {err}")
        return [], []
    except urllib3.exceptions.MaxRetryError as err:
        if isinstance(err.reason, urllib3.exceptions.SSLError) and isinstance(
            err.reason.args[0], ssl.SSLCertVerificationError
        ):
            logging.error("Connection failed: SSL certificate verification failed.")
            logging.error(
                "FIX: If using a self-signed certificate for local development, set 'MINIO_VERIFY_SSL = False' in your src/config.py file."
            )
        else:
            logging.error(f"A connection error occurred: {err}")
        return [], []
    except Exception as e:
        logging.error(
            f"An unexpected error occurred while checking bucket existence: {e}"
        )
        return [], []

    objects = client.list_objects(
        config.BUCKET_NAME, prefix=config.BRONZE_LAYER_PATH, recursive=True
    )

    image_paths = []
    label_paths = []

    for obj in objects:
        local_path = os.path.join("data", obj.object_name)

        os.makedirs(os.path.dirname(local_path), exist_ok=True)

        if not os.path.exists(local_path):
            logging.info(f"Downloading {obj.object_name} to {local_path}")
            client.fget_object(config.BUCKET_NAME, obj.object_name, local_path)

        if obj.object_name.endswith((".jpg", ".png")):
            image_paths.append(local_path)
        elif obj.object_name.endswith(".json"):
            label_paths.append(local_path)

    logging.info(f"Found {len(image_paths)} images and {len(label_paths)} labels.")

    try:
        os.makedirs("outputs/data", exist_ok=True)
        with open("outputs/data/local_manifest.json", "w") as f:
            json.dump(
                {
                    "bucket": config.BUCKET_NAME,
                    "prefix": config.BRONZE_LAYER_PATH,
                    "num_images": len(image_paths),
                    "num_labels": len(label_paths),
                },
                f,
                indent=2,
            )
    except Exception:
        pass

    if len(image_paths) != len(label_paths) or len(image_paths) == 0:
        logging.warning("Mismatch in number of images and labels or no data found.")

    return sorted(image_paths), sorted(label_paths)


class SpacecraftPoseDataset(Dataset):
    """
    Custom PyTorch Dataset for the SPEED dataset.
    Loads images and their corresponding pose vector labels.
    """

    def __init__(self, image_paths, label_paths, transform=None):
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transform = transform

        try:
            mlflow.set_tags(
                {
                    "transform.resize": f"{config.IMAGE_HEIGHT}x{config.IMAGE_WIDTH}",
                    "transform.normalize.mean": "[0.485,0.456,0.406]",
                    "transform.normalize.std": "[0.229,0.224,0.225]",
                }
            )
        except Exception:
            pass

        if self.transform is None:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((config.IMAGE_HEIGHT, config.IMAGE_WIDTH)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            image_path = self.image_paths[idx]
            image = Image.open(image_path).convert("RGB")

            image_tensor = self.transform(image)

            label_path = self.label_paths[idx]
            with open(label_path, "r") as f:
                label_data = json.load(f)

            quaternion = label_data["quaternion_w_xyz"]
            position = label_data["position_xyz"]

            pose_vector = quaternion + position
            pose_tensor = torch.tensor(pose_vector, dtype=torch.float32)

            return image_tensor, pose_tensor
        except KeyError as e:
            logging.warning(f"Key {e} not found in {label_path}. Skipping this sample.")
            return None, None
        except Exception as e:
            logging.error(f"Error loading sample {self.image_paths[idx]}: {e}")
            return None, None
