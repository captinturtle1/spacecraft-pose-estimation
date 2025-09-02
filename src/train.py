import os
import torch
import torch.optim as optim
import torch.nn as nn
import logging
import math
import time
import argparse
import csv
import random
import numpy as np
import mlflow
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, random_split
from src.mlflow_utils import set_basic_tags, log_model_signature_and_example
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


def set_seeds(seed=1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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

    mlflow.log_metrics({"num_train": len(train_dataset), "num_val": len(val_dataset)})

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

    set_seeds(1337)
    mlflow.set_experiment(config.MODEL_NAME_REG)  # group runs under one experiment
    with mlflow.start_run(run_name="train") as run:
        set_basic_tags()
        # hyperparams / config
        mlflow.log_params(
            {
                "image_size": f"{config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT}",
                "output_size": config.MODEL_OUTPUT_SIZE,
                "batch_size": config.BATCH_SIZE,
                "lr": config.LEARNING_RATE,
                "epochs": config.EPOCHS,
                "subset_fraction": config.DATA_SUBSET_FRACTION,
                "pretrained_backbone": True,
                "backbone": "MobileNetV2",
            }
        )

    model = KeypointMobileNetV2().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    logging.info("Starting model training...")
    rows = [("epoch", "train_loss", "val_loss", "epoch_seconds")]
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

        mlflow.log_metrics(
            {
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "epoch_seconds": epoch_time,
            },
            step=epoch + 1,
        )
        rows.append((epoch + 1, avg_train_loss, avg_val_loss, epoch_time))

        logging.info(
            f"Epoch [{epoch+1}/{config.EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Duration: {epoch_time:.2f}s"
        )

    os.makedirs("outputs/metrics", exist_ok=True)
    lc_path = os.path.join("outputs/metrics", "learning_curve.csv")
    with open(lc_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    mlflow.log_artifact(lc_path, artifact_path="metrics")

    os.makedirs(output_path, exist_ok=True)
    model_save_path = os.path.join(output_path, model_name)
    torch.save(model.state_dict(), model_save_path)
    logging.info(f"Training complete. Model saved to {model_save_path}")

    try:
        epochs = [r[0] for r in rows[1:]]
        tr = [r[1] for r in rows[1:]]
        va = [r[2] for r in rows[1:]]
        plt.figure()
        plt.plot(epochs, tr, label="train")
        plt.plot(epochs, va, label="val")
        plt.legend()
        plt.xlabel("epoch")
        plt.ylabel("loss")
        from src.mlflow_utils import log_plot_as_png

        log_plot_as_png(plt.gcf(), "learning_curve")
    except Exception as _:
        pass

    example = torch.randn(1, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH, device=device)
    signature = log_model_signature_and_example(model, example)


if __name__ == "__main__":
    args = parser.parse_args()
    train_model(args.output_path, args.model_name)
