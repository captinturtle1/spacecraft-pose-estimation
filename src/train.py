import os
import json
import time
import csv
import logging
import argparse
import random
import torch
import tempfile
import mlflow
import mlflow.pytorch

import numpy as np
import torch.nn as nn
import torch.optim as optim

from mlflow.tracking import MlflowClient
from torch.utils.data import DataLoader, random_split

from src import config
from src.data_processing import sync_data_from_minio, SpacecraftPoseDataset
from src.baseline_helpers import build_baseline_dataframe
from src.model import KeypointMobileNetV2


def require(name, val):
    if not val or (isinstance(val, str) and not val.strip()):
        raise RuntimeError(f"Missing required configuration: {name}")


require("MLFLOW_TRACKING_URI", config.MLFLOW_TRACKING_URI)
require("MINIO_ENDPOINT", config.MINIO_ENDPOINT)
require("MINIO_ACCESS_KEY", config.MINIO_ACCESS_KEY)
require("MINIO_SECRET_KEY", config.MINIO_SECRET_KEY)

scheme = "https" if config.MINIO_USE_SSL else "http"
s3_url = f"{scheme}://{config.MINIO_ENDPOINT}"

os.environ["MLFLOW_TRACKING_URI"] = config.MLFLOW_TRACKING_URI
os.environ["MLFLOW_S3_ENDPOINT_URL"] = s3_url
os.environ["AWS_ACCESS_KEY_ID"] = config.MINIO_ACCESS_KEY
os.environ["AWS_SECRET_ACCESS_KEY"] = config.MINIO_SECRET_KEY
os.environ["AWS_DEFAULT_REGION"] = config.MINIO_DEFAULT_REGION
os.environ["AWS_S3_ADDRESSING_STYLE"] = "path"
os.environ["AWS_EC2_METADATA_DISABLED"] = "true"

if config.MINIO_USE_SSL and not config.MINIO_VERIFY_SSL:
    os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"

mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

parser = argparse.ArgumentParser(description="Model Training Script")
parser.add_argument(
    "--output-path",
    type=str,
    default=config.MODEL_OUTPUT_DIR,
    help="Dir to save model.",
)
parser.add_argument(
    "--model-name",
    type=str,
    default=config.MODEL_NAME,
    help="Filename for saved model.",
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
        dataset, _ = random_split(
            full_dataset, [subset_size, len(full_dataset) - subset_size]
        )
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
    set_seeds(1337)

    mlflow.set_experiment(config.MODEL_NAME_REG)

    with mlflow.start_run(run_name="train") as run:
        logging.info("Computing drift baseline snapshot (images/targets stats)...")
        baseline_df = build_baseline_dataframe(train_loader, max_rows=2000)
        if baseline_df is None or baseline_df.empty:
            logging.warning("Baseline snapshot is empty; skipping baseline artifact.")
        else:
            os.makedirs("outputs/drift_baseline", exist_ok=True)
            baseline_path = os.path.join("outputs/drift_baseline", "baseline.parquet")
            baseline_df.to_parquet(baseline_path, index=False)
            manifest = {
                "schema_version": baseline_df.attrs.get(
                    "schema_version", "v1_img_chstats_targets"
                ),
                "rows": int(len(baseline_df)),
                "created_at": int(time.time()),
                "source": "train_loader",
                "notes": "Per-image channel statistics, entropy, saturation; plus simple target stats.",
            }
            with open(
                os.path.join("outputs/drift_baseline", "manifest.json"), "w"
            ) as f:
                json.dump(manifest, f, indent=2)

            mlflow.log_artifact(baseline_path, artifact_path="drift_baseline")
            mlflow.log_artifact(
                os.path.join("outputs/drift_baseline", "manifest.json"),
                artifact_path="drift_baseline",
            )
            logging.info(
                f"Logged drift baseline: rows={len(baseline_df)} → artifact_path=drift_baseline"
            )

        run_id = run.info.run_id
        exp_id = run.info.experiment_id
        mlflow.set_tag("ci_pipeline_id", config.PIPELINE_ID)
        logging.info(
            f"View run train at: {config.MLFLOW_TRACKING_URI}/#/experiments/{exp_id}/runs/{run_id}"
        )
        logging.info(
            f"View experiment at: {config.MLFLOW_TRACKING_URI}/#/experiments/{exp_id}"
        )

        mlflow.log_params(
            {
                "image_size": f"{config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT}",
                "output_size": config.MODEL_OUTPUT_SIZE,
                "batch_size": config.BATCH_SIZE,
                "lr": config.LEARNING_RATE,
                "epochs": config.EPOCHS,
                "subset_fraction": config.DATA_SUBSET_FRACTION,
                "backbone": "MobileNetV2",
                "pretrained_backbone": True,
                "device": "cuda" if torch.cuda.is_available() else "cpu",
            }
        )
        mlflow.log_metrics(
            {"num_train": len(train_dataset), "num_val": len(val_dataset)}
        )

        manifest_path = os.path.join("outputs", "data", "local_manifest.json")
        if os.path.exists(manifest_path):
            mlflow.log_artifact(manifest_path, artifact_path="data")

        model = KeypointMobileNetV2().to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

        rows = [("epoch", "train_loss", "val_loss", "epoch_seconds")]
        logging.info("Starting model training...")
        for epoch in range(config.EPOCHS):
            t0 = time.time()
            model.train()
            train_loss_sum = 0.0
            for images, keypoints in train_loader:
                if images is None:
                    continue
                images, keypoints = images.to(device), keypoints.to(device)
                optimizer.zero_grad()
                loss = criterion(model(images), keypoints)
                loss.backward()
                optimizer.step()
                train_loss_sum += loss.item()
            avg_train_loss = train_loss_sum / max(1, len(train_loader))

            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for images, keypoints in val_loader:
                    if images is None:
                        continue
                    images, keypoints = images.to(device), keypoints.to(device)
                    val_loss_sum += criterion(model(images), keypoints).item()
            avg_val_loss = val_loss_sum / max(1, len(val_loader))

            epoch_secs = time.time() - t0
            mlflow.log_metrics(
                {
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "epoch_seconds": epoch_secs,
                },
                step=epoch + 1,
            )
            rows.append((epoch + 1, avg_train_loss, avg_val_loss, epoch_secs))
            logging.info(
                f"Epoch [{epoch+1}/{config.EPOCHS}] | Train {avg_train_loss:.4f} | Val {avg_val_loss:.4f} | {epoch_secs:.2f}s"
            )

        os.makedirs("outputs/metrics", exist_ok=True)
        lc_csv = os.path.join("outputs/metrics", "learning_curve.csv")
        with open(lc_csv, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        mlflow.log_artifact(lc_csv, artifact_path="metrics")

        os.makedirs(output_path, exist_ok=True)
        model_path = os.path.join(output_path, model_name)
        torch.save(model.state_dict(), model_path)
        logging.info(f"Training complete. Model saved to {model_path}")
        mlflow.log_artifact(model_path, artifact_path="checkpoints")

        artifact_uri = mlflow.get_artifact_uri(f"checkpoints/{model_name}")
        out_dir = os.path.join("outputs", "mlflow")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "mlflow_data.json"), "w") as f:
            json.dump({"artifact_uri": artifact_uri}, f, indent=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            mlflow.pytorch.save_model(model, tmpdir)
            mlflow.log_artifacts(tmpdir, artifact_path="model")

        name = os.getenv("MLFLOW_REGISTER_NAME", config.MODEL_NAME_REG)
        res = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=name)
        logging.info(f"Registered model '{name}' version={res.version}")

        try:
            client = MlflowClient()
            for _ in range(60):
                mv = client.get_model_version(name=name, version=res.version)
                if mv.status == "READY":
                    break
                time.sleep(1)
            logging.info(f"Model version status: {mv.status}")
            logging.info(f"Model UI: {config.MLFLOW_TRACKING_URI}/#/models/{name}")
            logging.info(
                f"Version UI: {config.MLFLOW_TRACKING_URI}/#/models/{name}/versions/{res.version}"
            )
        except Exception as e:
            logging.warning(f"Could not poll model version status: {e}")


if __name__ == "__main__":
    args = parser.parse_args()
    train_model(args.output_path, args.model_name)
