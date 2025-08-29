import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import logging
import numpy as np

from src import config
from src.data_processing import sync_data_from_minio, SpacecraftPoseDataset
from src.model import KeypointMobileNetV2
from src.train import collate_fn  # We can reuse the collate_fn from the training script

# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def evaluate_model():
    """
    Loads the trained model and evaluates its performance on the validation set.
    """
    # --- 1. Data Preparation ---
    logging.info("Starting data synchronization from MinIO for evaluation...")
    image_paths, label_paths = sync_data_from_minio()

    if not image_paths:
        logging.error("No data found. Exiting evaluation.")
        return

    full_dataset = SpacecraftPoseDataset(
        image_paths=image_paths, label_paths=label_paths
    )

    # --- Use the same data subset logic as in training for consistency ---
    if config.DATA_SUBSET_FRACTION < 1.0:
        subset_size = int(len(full_dataset) * config.DATA_SUBSET_FRACTION)
        remainder_size = len(full_dataset) - subset_size
        dataset, _ = random_split(full_dataset, [subset_size, remainder_size])
    else:
        dataset = full_dataset

    # We will evaluate on the same 20% validation split used during training
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    _, val_dataset = random_split(dataset, [train_size, val_size])

    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )
    logging.info(f"Evaluating on {len(val_dataset)} validation samples.")

    # --- 2. Model Loading ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeypointMobileNetV2().to(device)
    model_path = os.path.join(config.MODEL_OUTPUT_DIR, config.MODEL_NAME)

    if not os.path.exists(model_path):
        logging.error(
            f"Model file not found at {model_path}. Please train the model first."
        )
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()  # Set model to evaluation mode
    logging.info(
        f"Model loaded from {model_path} and set to evaluation mode on device: {device}"
    )

    # --- 3. Evaluation Loop ---
    all_predictions = []
    all_ground_truths = []

    with torch.no_grad():
        for images, ground_truths in val_loader:
            if images is None:
                continue

            images = images.to(device)

            # Make predictions
            predictions = model(images)

            # Move predictions and ground truths to CPU and store them
            all_predictions.append(predictions.cpu().numpy())
            all_ground_truths.append(ground_truths.cpu().numpy())

    # Concatenate all batches into single numpy arrays
    if not all_predictions:
        logging.error("No valid data to evaluate.")
        return

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_ground_truths = np.concatenate(all_ground_truths, axis=0)

    # --- 4. Calculate Metrics ---
    # Split the 7D pose vector into quaternion (4) and position (3)
    pred_quaternions, pred_positions = all_predictions[:, :4], all_predictions[:, 4:]
    true_quaternions, true_positions = (
        all_ground_truths[:, :4],
        all_ground_truths[:, 4:],
    )

    # Calculate Mean Squared Error for each component
    mse_position = np.mean((pred_positions - true_positions) ** 2)
    mse_quaternion = np.mean((pred_quaternions - true_quaternions) ** 2)

    logging.info("--- Evaluation Results ---")
    logging.info(f"Position MSE: {mse_position:.6f}")
    logging.info(f"Quaternion MSE: {mse_quaternion:.6f}")
    logging.info("--------------------------")


if __name__ == "__main__":
    evaluate_model()
