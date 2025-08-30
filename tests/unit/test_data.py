# tests/test_data.py
import os
import json
import torch
from PIL import Image
import pytest
import sys

# Add the project root to the Python path to allow imports from src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data_processing import SpacecraftPoseDataset
from src import config

# --- Unit Test for the Dataset ---


@pytest.fixture
def dummy_data(tmp_path):
    """
    Creates temporary dummy image and label files for unit testing the dataset.
    `tmp_path` is a built-in pytest fixture that provides a temporary directory.
    """
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    image_dir.mkdir()
    label_dir.mkdir()

    # Create a dummy image file
    img_path = image_dir / "test_img.jpg"
    Image.new("RGB", (640, 480)).save(img_path)

    # Create a dummy label file
    label_path = label_dir / "test_img.json"
    label_content = {
        "quaternion_w_xyz": [1.0, 0.0, 0.0, 0.0],
        "position_xyz": [0.1, 0.2, 15.0],
    }
    with open(label_path, "w") as f:
        json.dump(label_content, f)

    return [str(img_path)], [str(label_path)]


def test_spacecraft_pose_dataset(dummy_data):
    """
    Unit test to verify that the SpacecraftPoseDataset correctly loads and
    processes a single data sample.
    """
    image_paths, label_paths = dummy_data

    dataset = SpacecraftPoseDataset(image_paths, label_paths)

    assert len(dataset) == 1

    # Retrieve the first (and only) item
    image_tensor, pose_tensor = dataset[0]

    # Check that the output shapes are correct
    assert image_tensor.shape == (3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH)
    assert pose_tensor.shape == (config.MODEL_OUTPUT_SIZE,)

    # Check that the output types are correct
    assert isinstance(image_tensor, torch.Tensor)
    assert isinstance(pose_tensor, torch.Tensor)
