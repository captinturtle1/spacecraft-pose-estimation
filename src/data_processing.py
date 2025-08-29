# src/data_processing.py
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

# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# --- MinIO Client and Data Synchronization ---


def get_minio_client():
    """Initializes and returns a MinIO client, optionally bypassing SSL verification."""
    http_client = None
    # If SSL is enabled but verification is disabled (for local dev with self-signed certs)
    if config.MINIO_USE_SSL and not config.MINIO_VERIFY_SSL:
        # Disable the warning that is printed to the console when making an insecure request.
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        logging.warning(
            "SSL certificate verification is disabled. This is not recommended for production."
        )
        http_client = urllib3.PoolManager(
            cert_reqs="CERT_NONE"  # Do not verify certificates
        )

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
        # Check if bucket exists to verify the connection.
        if not client.bucket_exists(config.BUCKET_NAME):
            logging.error(f"Bucket '{config.BUCKET_NAME}' does not exist.")
            return [], []
    except InvalidResponseError as err:
        # Catch the specific error when the client uses HTTP and the server expects HTTPS
        if "Client sent an HTTP request to an HTTPS server" in str(err):
            logging.error(
                "Connection failed: The client is using HTTP but the MinIO server expects HTTPS."
            )
            logging.error(
                "FIX: Please set 'MINIO_USE_SSL = True' in your src/config.py file."
            )
        else:
            logging.error(f"An unexpected MinIO response error occurred: {err}")
        return [], []  # Stop execution after a connection error
    except urllib3.exceptions.MaxRetryError as err:
        # Catch SSL verification errors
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

    # Get all objects from the bronze layer
    objects = client.list_objects(
        config.BUCKET_NAME, prefix=config.BRONZE_LAYER_PATH, recursive=True
    )

    image_paths = []
    label_paths = []

    for obj in objects:
        local_path = os.path.join("data", obj.object_name)

        # Create local directory if it doesn't exist
        os.makedirs(os.path.dirname(local_path), exist_ok=True)

        # Download file if it doesn't exist locally
        if not os.path.exists(local_path):
            logging.info(f"Downloading {obj.object_name} to {local_path}")
            client.fget_object(config.BUCKET_NAME, obj.object_name, local_path)

        # Sort paths into images and labels
        if obj.object_name.endswith((".jpg", ".png")):
            image_paths.append(local_path)
        elif obj.object_name.endswith(".json"):
            label_paths.append(local_path)

    logging.info(f"Found {len(image_paths)} images and {len(label_paths)} labels.")

    # Simple check to ensure we have matching pairs
    if len(image_paths) != len(label_paths) or len(image_paths) == 0:
        logging.warning("Mismatch in number of images and labels or no data found.")

    return sorted(image_paths), sorted(label_paths)


# --- PyTorch Dataset ---


class SpacecraftPoseDataset(Dataset):
    """
    Custom PyTorch Dataset for the SPEED dataset.
    Loads images and their corresponding pose vector labels.
    """

    def __init__(self, image_paths, label_paths, transform=None):
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transform = transform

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
            # Load image
            image_path = self.image_paths[idx]
            image = Image.open(image_path).convert("RGB")

            # Apply transformations
            image_tensor = self.transform(image)

            # Load corresponding label
            label_path = self.label_paths[idx]
            with open(label_path, "r") as f:
                label_data = json.load(f)

            # --- PIVOT: Load pose vector instead of keypoints ---
            quaternion = label_data["quaternion_w_xyz"]
            position = label_data["position_xyz"]

            # Concatenate into a single 7D pose vector
            pose_vector = quaternion + position
            pose_tensor = torch.tensor(pose_vector, dtype=torch.float32)

            return image_tensor, pose_tensor
        except KeyError as e:
            # If a key is missing, this sample is invalid.
            logging.warning(f"Key {e} not found in {label_path}. Skipping this sample.")
            return None, None  # Return None to be filtered by the collate_fn
        except Exception as e:
            # Catch any other potential errors during loading
            logging.error(f"Error loading sample {self.image_paths[idx]}: {e}")
            return None, None
