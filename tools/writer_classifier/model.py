"""Single-image eight-writer classifier; no conditioning labels enter the network."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class WriterClassifier(nn.Module):
    def __init__(self, num_writers=8, feature_dim=256):
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 3, stride=2, padding=1, bias=False)
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.projection = nn.Sequential(nn.Linear(512, feature_dim), nn.LayerNorm(feature_dim))
        self.classifier = nn.Linear(feature_dim, num_writers)

    def forward(self, x, return_features=False):
        projected = self.projection(self.backbone(x))
        logits = self.classifier(projected)
        if return_features:
            return logits, F.normalize(projected.float(), dim=1)
        return logits
