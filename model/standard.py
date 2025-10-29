from __future__ import annotations
import torch
from torch import nn
from model.lcbm import LCBM
from model.resnet import ResNet, CLIPResNet, PTCVResNet
from model.vit import VisionTransformer, Eva
from model.convnext import ConvNeXt
from model.type import ModelOutput

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from model.type import Backbone


class StandardClassifier(nn.Module):
    def __init__(self, num_features: int, num_classes: int) -> None:
        super().__init__()
        self.class_proj = nn.Linear(
            in_features=num_features,
            out_features=num_classes,
            bias=True
        )


class Standard(LCBM):
    def __init__(
        self, *,
        backbone: Backbone,
        num_classes: int,
    ) -> None:
        super().__init__(backbone=backbone, num_classes=num_classes)
        self.classifier = StandardClassifier(
            num_features=backbone.num_features,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor, mask_enabled: bool, extra: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if any([type(self.backbone) == x for x in (ResNet, VisionTransformer, Eva, ConvNeXt, CLIPResNet, PTCVResNet)]):
            features = self.backbone(x)
        else:
            raise ValueError(f"invalid backbone type: {type(self.backbone)}")

        logits = self.classifier.class_proj(features)
        return ModelOutput(features=features, concepts=None, concept_map=None, extended=None, logits=logits)


def get_standard(backbone: Backbone, num_classes: int, **kwargs) -> Standard:
    return Standard(backbone=backbone, num_classes=num_classes, **kwargs)
