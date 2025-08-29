import os
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import logging
import math
import time

from src import config
from src.data_processing import sync_data_from_minio, SpacecraftPoseDataset
from src.model import KeypointMobileNetV2

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def collate_fn(batch):
    """
    Custom collate function to filter out None values from a batch.
    This is used to handle samples that failed to load in the Dataset.
    """
    batch = list(filter(lambda x: x[0] is not None and x[1] is not None, batch))
    if not batch:
        return None, None

    return torch.utils.data.dataloader.default_collate(batch)


def train_model():
    """Main function to orchestrate the model training process."""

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
        num_valid_batches = 0
        for i, (images, keypoints) in enumerate(train_loader):
            if images is None:
                continue

            profiling_times = {}

            t0 = time.time()
            images = images.to(device)
            keypoints = keypoints.to(device)
            profiling_times["data_to_device"] = time.time() - t0

            t0 = time.time()
            optimizer.zero_grad()
            profiling_times["zero_grad"] = time.time() - t0

            t0 = time.time()
            outputs = model(images)
            profiling_times["forward_pass"] = time.time() - t0

            t0 = time.time()
            loss = criterion(outputs, keypoints)
            profiling_times["loss_calc"] = time.time() - t0

            t0 = time.time()
            loss.backward()
            profiling_times["backward_pass"] = time.time() - t0

            t0 = time.time()
            optimizer.step()
            profiling_times["optimizer_step"] = time.time() - t0

            running_loss += loss.item()
            num_valid_batches += 1

            if i < 5:
                timing_log = ", ".join(
                    [f"{k}: {v:.4f}s" for k, v in profiling_times.items()]
                )
                logging.info(
                    f"  Epoch {epoch+1}, Batch {i+1}/{len(train_loader)} | Loss: {loss.item():.4f} | Timings: [{timing_log}]"
                )

        avg_train_loss = (
            running_loss / num_valid_batches if num_valid_batches > 0 else 0.0
        )

        model.eval()
        val_loss = 0.0
        num_valid_val_batches = 0
        with torch.no_grad():
            for images, keypoints in val_loader:
                if images is None:
                    continue

                images = images.to(device)
                keypoints = keypoints.to(device)
                outputs = model(images)
                loss = criterion(outputs, keypoints)
                val_loss += loss.item()
                num_valid_val_batches += 1

        avg_val_loss = (
            val_loss / num_valid_val_batches if num_valid_val_batches > 0 else 0.0
        )
        epoch_time = time.time() - epoch_start_time

        logging.info(
            f"Epoch [{epoch+1}/{config.EPOCHS}] Summary | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Duration: {epoch_time:.2f}s"
        )

    os.makedirs(config.MODEL_OUTPUT_DIR, exist_ok=True)
    model_save_path = os.path.join(config.MODEL_OUTPUT_DIR, config.MODEL_NAME)
    torch.save(model.state_dict(), model_save_path)
    logging.info(f"Training complete. Model saved to {model_save_path}")


if __name__ == "__main__":
    train_model()
