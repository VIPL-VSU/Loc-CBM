from __future__ import annotations
import torch.nn as nn

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from model.type import Backbone


class LCBM(nn.Module):
    def __init__(self, *, backbone: Backbone, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.concept_mask = None
        self.classifier = None
