import torch
import timm

from timm.models.convnext import ConvNeXt

from typing import Callable

class LocalizableConvNeXt(ConvNeXt):
    def _localizable_init(self, *args, **kwargs) -> None:
        if self.head:
            del self.head
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [bs, 1024, 7, 7] for 224
        return self.forward_features(x)


def _convnext(
    *,
    model_name: str,
    pretrained: bool = True,
    **kwargs,
) -> tuple[ConvNeXt, Callable]:
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=0,  # remove classifier nn.Linear
    )
    data_config = timm.data.resolve_model_data_config(model)
    # here use is_training = False even for training
    transforms = timm.data.create_transform(**data_config, is_training=False)
    return model, transforms


def _localizable_convnext(
    *,
    model_name: str,
    pretrained: bool = True,
    **kwargs,
) -> tuple[LocalizableConvNeXt, Callable]:
    model, transforms = _convnext(
        model_name=model_name,
        pretrained=pretrained,
        **kwargs,
    )
    # some hack to change the class of the model
    if type(model) == ConvNeXt:
        model.__class__ = LocalizableConvNeXt
    else:
        raise NotImplementedError
    model._localizable_init()
    return model, transforms


def convnext_base(*, weights=None, **kwargs) -> tuple[ConvNeXt, Callable]:
    assert weights in [None, "DEFAULT"]
    return _convnext(
        model_name="convnext_base.fb_in22k_ft_in1k",
        pretrained=(weights == "DEFAULT"),
        **kwargs,
    )


def localizable_convnext_base(*, weights=None, **kwargs) -> tuple[LocalizableConvNeXt, Callable]:
    assert weights in [None, "DEFAULT"]
    model, transform = _localizable_convnext(
        model_name="convnext_base.fb_in22k_ft_in1k",
        pretrained=(weights == "DEFAULT"),
        **kwargs,
    )
    # some hack to make LCBM happy
    model.reduction = 7
    return model, transform
