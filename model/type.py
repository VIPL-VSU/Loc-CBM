from __future__ import annotations
import torch
from typing import TYPE_CHECKING, NamedTuple

ModelOutput = NamedTuple("ModelOutput", [
    ("features", torch.Tensor),
    ("concept_map", torch.Tensor | None),
    ("concepts", torch.Tensor | None),
    ("logits", torch.Tensor),
])

if TYPE_CHECKING:
    from model.resnet import ResNet, LocalizableResNet
    from model.vit import VisionTransformer, LocalizableVisionTransformer
    from model.vit import Eva, LocalizableEva
    from model.convnext import ConvNeXt, LocalizableConvNeXt
    from model.mask import ICNNMask, GaussianMask

    Backbone = ResNet | LocalizableResNet | VisionTransformer | LocalizableVisionTransformer | Eva | LocalizableEva | ConvNeXt | LocalizableConvNeXt
    MaskLayer = ICNNMask | GaussianMask
