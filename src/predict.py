import os
import torch
import io
import logging
import numpy as np

from fastapi import FastAPI, UploadFile, File
from contextlib import asynccontextmanager
from torchvision import transforms
from PIL import Image

from src import config
from src.model import KeypointMobileNetV2
from src.drift_emit import emit_stats_async

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

model_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles startup and shutdown events. This is the modern replacement for
    on_event("startup") and on_event("shutdown").
    """
    model_path = os.path.join(config.MODEL_OUTPUT_DIR, config.MODEL_NAME)

    if not os.path.exists(model_path):
        logging.error(
            f"Model file not found at {model_path}. The API will not be able to serve predictions."
        )
        model_state["model"] = None
        model_state["device"] = None
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = KeypointMobileNetV2()
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()

        model_state["model"] = model
        model_state["device"] = device
        logging.info(f"Model loaded successfully on device: {device}")

    yield

    model_state.clear()
    logging.info("Model unloaded and resources cleaned up.")


app = FastAPI(title="Spacecraft Pose Estimation API", lifespan=lifespan)


def transform_image(image_bytes: bytes) -> torch.Tensor:
    """Apply the same transformations as in training to the input image."""
    transform = transforms.Compose(
        [
            transforms.Resize((config.IMAGE_HEIGHT, config.IMAGE_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return transform(image).unsqueeze(0)


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an image file, runs inference, and returns the predicted 3D pose.
    """
    model = model_state.get("model")
    device = model_state.get("device")

    if model is None or device is None:
        return {"error": "Model is not loaded or available."}, 503

    image_bytes = await file.read()

    tensor = transform_image(image_bytes).to(device)

    emit_stats_async(
        tensor,
        meta={
            "isvc": os.getenv("ISVC_NAME", "posemod"),
            "ns": os.getenv("POD_NAMESPACE", "unknown"),
            "env": os.getenv("DEPLOY_ENV", "unknown"),
        },
    )

    with torch.no_grad():
        output = model(tensor)

    pose_vector = output.cpu().numpy().flatten()

    quaternion = pose_vector[:4].tolist()
    position = pose_vector[4:].tolist()

    return {
        "predicted_pose": {"quaternion_w_xyz": quaternion, "position_xyz": position}
    }


@app.get("/version/")
def get_version():
    return {"version": os.getenv("CI_PIPELINE_IID", "unknown")}


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Spacecraft Pose Estimation API. Use the /predict endpoint to get a 3D pose."
    }
