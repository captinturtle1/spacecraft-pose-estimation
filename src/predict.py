# src/predict.py
import os
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torch
from torchvision import transforms
import io
import logging
import numpy as np
from contextlib import asynccontextmanager

from src import config
from src.model import KeypointMobileNetV2

# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# --- App Lifespan for Model Loading ---
# This dictionary will hold our model and device, acting as a simple state manager.
model_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles startup and shutdown events. This is the modern replacement for
    on_event("startup") and on_event("shutdown").
    """
    # --- Startup ---
    # Load the model and set the device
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
        model.eval()  # Set model to evaluation mode

        model_state["model"] = model
        model_state["device"] = device
        logging.info(f"Model loaded successfully on device: {device}")

    yield  # The application runs while the lifespan context is active

    # --- Shutdown ---
    # Clear the model state
    model_state.clear()
    logging.info("Model unloaded and resources cleaned up.")


app = FastAPI(title="Spacecraft Pose Estimation API", lifespan=lifespan)


# --- Image Transformation ---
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
    return transform(image).unsqueeze(0)  # Add batch dimension


# --- API Endpoint ---
@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an image file, runs inference, and returns the predicted 3D pose.
    """
    model = model_state.get("model")
    device = model_state.get("device")

    if model is None or device is None:
        return {"error": "Model is not loaded or available."}, 503

    # Read image bytes
    image_bytes = await file.read()

    # Transform the image and move it to the correct device
    tensor = transform_image(image_bytes).to(device)

    # Make prediction
    with torch.no_grad():
        output = model(tensor)

    # Convert output tensor to a numpy array
    pose_vector = output.cpu().numpy().flatten()

    # Split the 7D vector back into its components
    quaternion = pose_vector[:4].tolist()
    position = pose_vector[4:].tolist()

    return {
        "predicted_pose": {"quaternion_w_xyz": quaternion, "position_xyz": position}
    }


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Spacecraft Pose Estimation API. Use the /predict endpoint to get a 3D pose."
    }
