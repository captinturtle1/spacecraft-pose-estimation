import os
from PIL import Image
import pytest
import requests

ENDPOINT_BASE_URL = os.getenv(
    "KSERVE_ENDPOINT",
    "http://a077d42200460495f90481b4449127ee-901120628.us-west-2.elb.amazonaws.com",
)
PREDICT_ROUTE = f"{ENDPOINT_BASE_URL}/qa/predict/"


def test_predict_endpoint_live():
    """
    Integration test for the live /predict endpoint.
    This test simulates a real API request with a dummy image by sending it
    as multipart/form-data.
    """
    if not ENDPOINT_BASE_URL:
        pytest.fail(
            "KSERVE_ENDPOINT environment variable is not set. Cannot run live integration test."
        )

    dummy_image_path = "dummy_test_image.jpg"
    Image.new("RGB", (100, 100)).save(dummy_image_path)

    try:
        with open(dummy_image_path, "rb") as f:
            response = requests.post(
                PREDICT_ROUTE, files={"file": ("test.jpg", f, "image/jpeg")}
            )

        response.raise_for_status()

    except requests.exceptions.RequestException as e:
        pytest.fail(f"Request to the endpoint {PREDICT_ROUTE} failed: {e}")

    finally:
        os.remove(dummy_image_path)

    assert response.status_code == 200

    data = response.json()

    assert "predicted_pose" in data
    assert "quaternion_w_xyz" in data["predicted_pose"]
    assert "position_xyz" in data["predicted_pose"]

    assert len(data["predicted_pose"]["quaternion_w_xyz"]) == 4
    assert len(data["predicted_pose"]["position_xyz"]) == 3
