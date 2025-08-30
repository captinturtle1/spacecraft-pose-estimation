import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from src import config


class KeypointMobileNetV2(nn.Module):
    """
    A MobileNetV2 model adapted for a regression task (like pose estimation).

    This model uses a pre-trained MobileNetV2 as a backbone for feature extraction
    and adds a custom regression head to predict a vector of values.
    """

    def __init__(self, pretrained=True):
        super(KeypointMobileNetV2, self).__init__()

        if pretrained:
            weights = MobileNet_V2_Weights.IMAGENET1K_V1
            self.mobilenet = mobilenet_v2(weights=weights)
        else:
            self.mobilenet = mobilenet_v2()

        for param in self.mobilenet.parameters():
            param.requires_grad = False

        in_features = self.mobilenet.classifier[1].in_features

        self.mobilenet.classifier = nn.Linear(in_features, config.MODEL_OUTPUT_SIZE)

        for param in self.mobilenet.classifier.parameters():
            param.requires_grad = True

    def forward(self, x):
        """Defines the forward pass of the model."""
        return self.mobilenet(x)


if __name__ == "__main__":
    model = KeypointMobileNetV2()
    print(model)

    dummy_input = torch.randn(1, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH)

    output = model(dummy_input)

    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (1, config.MODEL_OUTPUT_SIZE)
    print("Model architecture and output shape are correct.")
