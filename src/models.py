"""ImageNet-pretrained lightweight CNNs with a new six-way output layer."""
import torch.nn as nn
from torchvision import models


def build_model(name, num_classes, pretrained=True):
    try:
        if name == "mobilenet_v3_small":
            w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.mobilenet_v3_small(weights=w)
            # classifier = Linear(576,1024) -> Hardswish -> Dropout -> Linear(1024,1000)
            m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        elif name == "shufflenet_v2_x0_5":
            w = models.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.shufflenet_v2_x0_5(weights=w)
            m.fc = nn.Linear(m.fc.in_features, num_classes)
        elif name == "squeezenet1_1":
            w = models.SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.squeezenet1_1(weights=w)
            # classifier = Dropout -> Conv2d(512,1000,1) -> ReLU -> AdaptiveAvgPool
            m.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
            m.num_classes = num_classes
        else:
            raise ValueError(f"Unknown model '{name}'")
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(
            f"Could not load ImageNet weights for {name}. The first run needs an internet "
            f"connection to download them (about 2-10 MB each). Original error: {e}"
        ) from e
    return m


def count_params(model):
    return sum(p.numel() for p in model.parameters())
