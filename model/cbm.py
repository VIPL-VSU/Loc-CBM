from __future__ import annotations
import torch
from torch import nn
from model.lcbm import LCBM
from model.resnet import ResNet, LocalizableResNet, LocalizableCLIPResNet, LocalizablePTCVResNet
from model.vit import VisionTransformer, LocalizableVisionTransformer, Eva, LocalizableEva
from model.convnext import ConvNeXt, LocalizableConvNeXt
from model.type import ModelOutput
from model.mask import ICNNMask, GaussianMask

from typing import TYPE_CHECKING, Literal
if TYPE_CHECKING:
    from model.type import Backbone


class CBMClassifier(nn.Module):
    def __init__(self, num_features: int, num_concepts: int, num_classes: int) -> None:
        super().__init__()
        self.concept_proj = nn.Linear(
            in_features=num_features,
            out_features=num_concepts,
            bias=False
        )
        self.class_proj = nn.Linear(
            in_features=num_concepts,
            out_features=num_classes,
            bias=False
        )


class CBM(LCBM):
    def __init__(
        self, *,
        backbone: Backbone,
        num_classes: int,
        num_concepts: int,
    ) -> None:
        super().__init__(backbone=backbone, num_classes=num_classes)
        self.num_concepts = num_concepts
        self.classifier = CBMClassifier(
            num_features=backbone.num_features,
            num_concepts=num_concepts,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor, mask_enabled: bool, extra: float) -> ModelOutput:
        if any([type(self.backbone) == x for x in (ResNet, VisionTransformer, Eva, ConvNeXt)]):
            features = self.backbone(x)
        else:
            raise ValueError(f"invalid backbone type: {type(self.backbone)}")

        concepts = self.classifier.concept_proj(features)
        logits = self.classifier.class_proj(concepts)
        return ModelOutput(features=features, concept_map=None, concepts=concepts, logits=logits)


class MaskedCBM(LCBM):
    def __init__(
        self, *,
        backbone: Backbone,
        num_classes: int,
        num_concepts: int,
        mask_type: Literal["icnn", "gaussian"] = "gaussian",
        argmax_mode: Literal["hard", "soft"] = "hard",
        softmax_temp: float = 1000.0,
    ) -> None:
        assert type(backbone) in (LocalizableResNet, LocalizableCLIPResNet, LocalizablePTCVResNet,
                                  LocalizableVisionTransformer, LocalizableEva, LocalizableConvNeXt)
        super().__init__(backbone=backbone, num_classes=num_classes)
        self.num_concepts = num_concepts
        self.classifier = CBMClassifier(
            num_features=backbone.num_features,
            num_concepts=num_concepts,
            num_classes=num_classes,
        )

        if mask_type == "icnn":
            mask_layer = ICNNMask
        elif mask_type == "gaussian":
            mask_layer = GaussianMask
        else:
            raise NotImplementedError

        self.mask = mask_layer(
            size=backbone.reduction,
            argmax_mode=argmax_mode,
            softmax_temp=softmax_temp,
        )

        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

    def forward(self, x: torch.Tensor, mask_enabled: bool, extra: float) -> ModelOutput:
        features = self.backbone(x)
        concept_map = torch.einsum(
            "ndhw,cd->nchw", features, self.classifier.concept_proj.weight)
        if mask_enabled:
            masked_concept_map = self.mask(concept_map, extra)
            concepts = self.avgpool(masked_concept_map)
        else:
            concepts = self.avgpool(concept_map)
        concepts = torch.flatten(concepts, 1)
        logits = self.classifier.class_proj(concepts)

        return ModelOutput(features=features, concept_map=concept_map, concepts=concepts, logits=logits)


def get_cbm(backbone: Backbone, num_classes: int, num_concepts: int, **kwargs) -> CBM:
    return CBM(
        backbone=backbone,
        num_classes=num_classes,
        num_concepts=num_concepts,
        **kwargs
    )


def get_masked_cbm(backbone: Backbone, num_classes: int, num_concepts: int, **kwargs) -> MaskedCBM:
    return MaskedCBM(
        backbone=backbone,
        num_classes=num_classes,
        num_concepts=num_concepts,
        **kwargs
    )
