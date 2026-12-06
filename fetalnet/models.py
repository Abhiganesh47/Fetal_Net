"""AlexNet, ResNet-18, ResNet-18 + CBAM, and an LSTM sequence classifier.

CBAM modules added on top of a pretrained ResNet-18 are initialized near the
identity so the backbone is not rescaled at step zero. They are still randomly
trained attention, not anatomical detectors.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import AlexNet_Weights, ResNet18_Weights, alexnet, resnet18

MODEL_NAMES = ("alexnet", "resnet18", "fetalnet", "temporal")


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled_average = x.mean(dim=(2, 3))
        pooled_max = x.amax(dim=(2, 3))
        scale = torch.sigmoid(self.mlp(pooled_average) + self.mlp(pooled_max))
        return x * scale.view(x.shape[0], x.shape[1], 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        scale = torch.sigmoid(self.conv(torch.cat([average, maximum], dim=1)))
        return x * scale


class CBAM(nn.Module):
    """Convolutional block attention: channel scale, then spatial scale."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class AlexNetClassifier(nn.Module):
    model_name = "alexnet"

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = AlexNet_Weights.DEFAULT if pretrained else None
        self.net = alexnet(weights=weights)
        in_features = self.net.classifier[-1].in_features
        self.net.classifier[-1] = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResNet18Classifier(nn.Module):
    model_name = "resnet18"

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @property
    def gradcam_target(self) -> nn.Module:
        return self.net.layer4


class FetalNet(nn.Module):
    """ResNet-18 with a CBAM block after each residual stage."""

    model_name = "fetalnet"

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        base = resnet18(weights=weights)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.cbam1 = CBAM(64)
        self.cbam2 = CBAM(128)
        self.cbam3 = CBAM(256)
        self.cbam4 = CBAM(512)
        self.fc = nn.Linear(512, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.cbam1(self.layer1(x))
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(self.forward_features(x))
        return self.fc(torch.flatten(x, 1))

    @property
    def gradcam_target(self) -> nn.Module:
        return self.cbam4


class TemporalClassifier(nn.Module):
    """ResNet-18 frame embeddings followed by a unidirectional LSTM.

    The clip label is read from the final LSTM hidden state. Frames must
    already be ordered. This is a sequence baseline, not a tracker.
    """

    model_name = "temporal"

    def __init__(self, num_classes: int, pretrained: bool = True, hidden_size: int = 256) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        # Drop the classification layer and keep global pooling, leaving 512-D frames.
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])
        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, frames: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5:
            raise ValueError("temporal model expects frames shaped (batch, time, channels, height, width)")
        batch, time, channels, height, width = frames.shape
        encoded = self.encoder(frames.reshape(batch * time, channels, height, width))
        encoded = encoded.flatten(1).view(batch, time, -1)
        packed = nn.utils.rnn.pack_padded_sequence(
            encoded,
            lengths.detach().long().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        return self.fc(hidden[-1])


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if num_classes < 2:
        raise ValueError("At least two classes are required")
    key = name.lower()
    if key == "alexnet":
        return AlexNetClassifier(num_classes, pretrained=pretrained)
    if key == "resnet18":
        return ResNet18Classifier(num_classes, pretrained=pretrained)
    if key == "fetalnet":
        return FetalNet(num_classes, pretrained=pretrained)
    if key == "temporal":
        return TemporalClassifier(num_classes, pretrained=pretrained)
    known = ", ".join(MODEL_NAMES)
    raise ValueError(f"Unknown model {name!r}. Choose one of: {known}")


def supports_gradcam(model: nn.Module) -> bool:
    target = getattr(model, "gradcam_target", None)
    return target is not None
