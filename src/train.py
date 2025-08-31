import os
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import logging
import math
import time
import argparse

from src import config
from src.data_processing import sync_data_from_minio, SpacecraftPoseDataset
from src.model import KeypointMobileNetV2

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

parser = argparse.ArgumentParser(description="Model Training Script")
parser.add_argument(
    "--output-path",
    type=str,
    default=config.MODEL_OUTPUT_DIR,
    help="Directory path to save the trained model.",
)
parser.add_argument(
    "--model-name",
    type=str,
    default=config.MODEL_NAME,
    help="Filename for the saved model.",
)


def collate_fn(batch):
    batch = list(filter(lambda x: x[0] is not None and x[1] is not None, batch))
    if not batch:
        return None, None
    return torch.utils.data.dataloader.default_collate(batch)


def train_model(output_path, model_name):
    logging.info("Starting data synchronization from MinIO...")
    image_paths, label_paths = sync_data_from_minio()

    if not image_paths:
        logging.error("No data found. Exiting training.")
        return

    full_dataset = SpacecraftPoseDataset(
        image_paths=image_paths, label_paths=label_paths
    )

    if config.DATA_SUBSET_FRACTION < 1.0:
        subset_size = int(len(full_dataset) * config.DATA_SUBSET_FRACTION)
        remainder_size = len(full_dataset) - subset_size
        dataset, _ = random_split(full_dataset, [subset_size, remainder_size])
        logging.info(
            f"Using a subset of the data: {subset_size} samples ({config.DATA_SUBSET_FRACTION * 100:.0f}%)"
        )
    else:
        dataset = full_dataset
        logging.info("Using the full dataset.")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )
    logging.info(
        f"Data loaded: {len(train_dataset)} training samples, {len(val_dataset)} validation samples."
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    model = KeypointMobileNetV2().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    logging.info("Starting model training...")
    for epoch in range(config.EPOCHS):
        epoch_start_time = time.time()
        model.train()
        running_loss = 0.0
        for i, (images, keypoints) in enumerate(train_loader):
            if images is None:
                continue
            images = images.to(device)
            keypoints = keypoints.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, keypoints)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_train_loss = (
            running_loss / len(train_loader) if len(train_loader) > 0 else 0.0
        )

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, keypoints in val_loader:
                if images is None:
                    continue
                images = images.to(device)
                keypoints = keypoints.to(device)
                outputs = model(images)
                loss = criterion(outputs, keypoints)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        epoch_time = time.time() - epoch_start_time

        logging.info(
            f"Epoch [{epoch+1}/{config.EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Duration: {epoch_time:.2f}s"
        )

    os.makedirs(output_path, exist_ok=True)
    model_save_path = os.path.join(output_path, model_name)
    torch.save(model.state_dict(), model_save_path)
    logging.info(f"Training complete. Model saved to {model_save_path}")


if __name__ == "__main__":
    args = parser.parse_args()
    train_model(args.output_path, args.model_name)
