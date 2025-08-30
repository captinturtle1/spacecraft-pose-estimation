# tests/test_api.py
import os
from PIL import Image
import pytest
from fastapi.testclient import TestClient
import sys

# Add the project root to the Python path to allow imports from src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.predict import app  # Import the FastAPI app

# --- Integration Test for the API Endpoint ---


def test_predict_endpoint():
    """
    Integration test for the /predict endpoint.
    This test simulates a real API request with a dummy image.
    Note: This test requires a trained model to be present in the `outputs/models` directory.
    """
    # Using the TestClient as a context manager inside the test function
    # ensures that the app's lifespan events (startup and shutdown) are
    # properly handled for each test run.
    with TestClient(app) as client:
        # Create a dummy image in memory
        dummy_image_path = "dummy_test_image.jpg"
        Image.new("RGB", (100, 100)).save(dummy_image_path)

        with open(dummy_image_path, "rb") as f:
            response = client.post(
                "/predict/", files={"file": ("test.jpg", f, "image/jpeg")}
            )

        # Clean up the dummy image
        os.remove(dummy_image_path)

        # Assert that the request was successful
        assert response.status_code == 200

        # Assert that the response contains the expected keys
        data = response.json()
        assert "predicted_pose" in data
        assert "quaternion_w_xyz" in data["predicted_pose"]
        assert "position_xyz" in data["predicted_pose"]

        # Assert that the output values have the correct length
        assert len(data["predicted_pose"]["quaternion_w_xyz"]) == 4
        assert len(data["predicted_pose"]["position_xyz"]) == 3
