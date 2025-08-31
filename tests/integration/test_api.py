import os
from PIL import Image
import pytest
from fastapi.testclient import TestClient
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.predict import app


def test_predict_endpoint():
    """
    Integration test for the /predict endpoint.
    This test simulates a real API request with a dummy image.
    Note: This test requires a trained model to be present in the `outputs/models` directory.
    """
    with TestClient(app) as client:
        dummy_image_path = "dummy_test_image.jpg"
        Image.new("RGB", (100, 100)).save(dummy_image_path)

        with open(dummy_image_path, "rb") as f:
            response = client.post(
                "/predict/", files={"file": ("test.jpg", f, "image/jpeg")}
            )

        os.remove(dummy_image_path)

        assert response.status_code == 200

        data = response.json()
        assert "predicted_pose" in data
        assert "quaternion_w_xyz" in data["predicted_pose"]
        assert "position_xyz" in data["predicted_pose"]

        assert len(data["predicted_pose"]["quaternion_w_xyz"]) == 4
        assert len(data["predicted_pose"]["position_xyz"]) == 3
