import torch
import timm

from timm.models.eva import Eva
from timm.models.vision_transformer import VisionTransformer

from typing import Callable


class LocalizableVisionTransformer(VisionTransformer):
    def _localizable_init(self, *args, **kwargs) -> None:
        self.reduction = self.feature_info[-1]["reduction"]
        assert type(self.reduction) == int
        if self.attn_pool:
            del self.attn_pool
        if self.global_pool:
            del self.global_pool
        if self.fc_norm:
            del self.fc_norm
        if self.head_drop:
            del self.head_drop
        if self.head:
            del self.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [bs, num_prefix_tokens + h * w, num_features]
        x = self.forward_features(x)
        assert x.shape == (x.size(0), self.num_prefix_tokens +
                           self.reduction * self.reduction, self.num_features)

        x = x[:, self.num_prefix_tokens:, :].transpose(1, 2).contiguous()
        return x.reshape(-1, self.num_features, self.reduction, self.reduction)


class LocalizableEva(Eva):
    def _localizable_init(self, *args, **kwargs) -> None:
        self.reduction = self.feature_info[-1]["reduction"]
        assert type(self.reduction) == int
        if self.global_pool:
            del self.global_pool
        if self.fc_norm:
            del self.fc_norm
        if self.head_drop:
            del self.head_drop
        if self.head:
            del self.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [bs, num_prefix_tokens + h * w, num_features]
        x = self.forward_features(x)
        assert x.shape == (x.size(0), self.num_prefix_tokens +
                           self.reduction * self.reduction, self.num_features)

        x = x[:, self.num_prefix_tokens:, :].transpose(1, 2).contiguous()
        return x.reshape(-1, self.num_features, self.reduction, self.reduction)


def _vision_transformer(
    *,
    model_name: str,
    pretrained: bool = True,
    **kwargs,
) -> tuple[VisionTransformer, Callable]:

    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=0,  # remove classifier nn.Linear
    )
    data_config = timm.data.resolve_model_data_config(model)
    # here use is_training = False even for training
    transforms = timm.data.create_transform(**data_config, is_training=False)
    return model, transforms


def _localizable_vision_transformer(
    *,
    model_name: str,
    pretrained: bool = True,
    **kwargs,
) -> tuple[LocalizableVisionTransformer, Callable]:

    model, transforms = _vision_transformer(
        model_name=model_name,
        pretrained=pretrained,
        **kwargs,
    )
    # some hack to change the class of the model
    if type(model) == VisionTransformer:
        model.__class__ = LocalizableVisionTransformer
    elif type(model) == Eva:
        model.__class__ = LocalizableEva
    else:
        raise NotImplementedError
    model._localizable_init()
    return model, transforms


def vit_base_patch16(*, weights=None, **kwargs) -> tuple[Eva, Callable]:
    assert weights in [None, "DEFAULT"]
    return _vision_transformer(
        model_name="vit_base_patch16_rope_reg1_gap_256.sbb_in1k",
        pretrained=(weights == "DEFAULT"),
        **kwargs,
   )


def vit_mediumd_patch16(*, weights=None, **kwargs) -> tuple[VisionTransformer, Callable]:
    assert weights in [None, "DEFAULT"]
    return _vision_transformer(
        model_name="vit_mediumd_patch16_reg4_gap_256.sbb_in12k_ft_in1k",
        pretrained=(weights == "DEFAULT"),
        **kwargs,
    )


def vit_large_patch16(*, weights=None, **kwargs) -> tuple[VisionTransformer, Callable]:
    assert weights in [None, "DEFAULT"]
    return _vision_transformer(
        model_name="vit_large_patch16_siglip_gap_256.webli",
        pretrained=(weights == "DEFAULT"),
        **kwargs,
    )


def localizable_vit_base_patch16(*, weights=None, **kwargs) -> tuple[LocalizableEva, Callable]:
    assert weights in [None, "DEFAULT"]
    return _localizable_vision_transformer(
        model_name="vit_base_patch16_rope_reg1_gap_256.sbb_in1k",
        pretrained=(weights == "DEFAULT"),
        **kwargs,
    )


def localizable_vit_mediumd_patch16(*, weights=None, **kwargs) -> tuple[LocalizableVisionTransformer, Callable]:
    assert weights in [None, "DEFAULT"]
    return _localizable_vision_transformer(
        model_name="vit_mediumd_patch16_reg4_gap_256.sbb_in12k_ft_in1k",
        pretrained=(weights == "DEFAULT"),
        **kwargs,
    )

def localizable_vit_large_patch16(*, weights=None, **kwargs) -> tuple[LocalizableVisionTransformer, Callable]:
    assert weights in [None, "DEFAULT"]
    return _localizable_vision_transformer(
        model_name="vit_large_patch16_siglip_gap_256.webli",
        pretrained=(weights == "DEFAULT"),
        **kwargs,
    )
