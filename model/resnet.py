import torch
from torch import Tensor, nn
from torchvision.models import resnet as torch_resnet
import clip.model as clip_model
from pytorchcv.models import resnet as ptcv_resnet
from pytorchcv.model_provider import get_model as ptcv_get_model

from typing import TYPE_CHECKING, Callable, Literal
if TYPE_CHECKING:
    from torchvision.models import Weights


RESNET_LAYER_OUT_SIZE = {
    224: {
        "layer1": 56,
        "layer2": 28,
        "layer3": 14,
        "layer4": 7,
    },
    448: {
        "layer1": 112,
        "layer2": 56,
        "layer3": 28,
        "layer4": 14,
    },
}


class ResNet(torch_resnet.ResNet):
    def __init__(
        self,
        block: torch_resnet.BasicBlock | torch_resnet.Bottleneck,
        layers: list[int],
        **kwargs
    ) -> None:
        super().__init__(block, layers, **kwargs)
        del self.fc
        if block == torch_resnet.BasicBlock:
            self.num_features = 512
        elif block == torch_resnet.Bottleneck:
            self.num_features = 2048
        else:
            raise NotImplementedError

    def _forward_impl(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        return x


class LocalizableResNet(torch_resnet.ResNet):
    def __init__(
        self,
        block: torch_resnet.BasicBlock | torch_resnet.Bottleneck,
        layers: list[int],
        *,
        crop_size: int = 224,
        **kwargs
    ) -> None:
        super().__init__(block, layers, **kwargs)
        del self.avgpool
        del self.fc
        if block == torch_resnet.BasicBlock:
            self.num_features = 512
        elif block == torch_resnet.Bottleneck:
            self.num_features = 2048
        else:
            raise NotImplementedError

        self.reduction = RESNET_LAYER_OUT_SIZE[crop_size]["layer4"]

    def _forward_impl(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x


class CLIPResNet(clip_model.ModifiedResNet):
    def __init__(self, layers, *, crop_size=224, **kwargs):
        super().__init__(layers, output_dim=1024, heads=32, input_resolution=crop_size, width=64, **kwargs)
        self.num_features = 1024


class LocalizableCLIPResNet(clip_model.ModifiedResNet):
    def __init__(self, layers, *, crop_size=224, **kwargs):
        super().__init__(layers, output_dim=1024, heads=32, input_resolution=crop_size, width=64, **kwargs)
        self.attnpool = nn.Identity()
        self.num_features = 2048
        self.reduction = RESNET_LAYER_OUT_SIZE[crop_size]["layer4"]


class PTCVResNet(ptcv_resnet.ResNet):
    def _init(self) -> None:
        self.num_features = self.output.in_features
        if self.output:
            del self.output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return x.view(x.size(0), -1)


class LocalizablePTCVResNet(ptcv_resnet.ResNet):
    def _localizable_init(self, *, crop_size=224, **kwargs) -> None:
        self.reduction = RESNET_LAYER_OUT_SIZE[crop_size]["layer4"]
        self.features.final_pool = nn.Identity()
        self.num_features = self.output.in_features
        if self.output:
            del self.output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


def _resnet(
    block: torch_resnet.BasicBlock | torch_resnet.Bottleneck,
    layers: list[int],
    weights: torch_resnet.WeightsEnum | None,
    progress: bool,
    **kwargs,
) -> ResNet:
    model = ResNet(block, layers, **kwargs)
    if weights is not None:
        state_dict = weights.get_state_dict(progress=progress)
        del state_dict["fc.weight"]
        del state_dict["fc.bias"]
        model.load_state_dict(state_dict, strict=True)

    return model


def _localizable_resnet(
    block: torch_resnet.BasicBlock | torch_resnet.Bottleneck,
    layers: list[int],
    weights: torch_resnet.WeightsEnum | None,
    progress: bool,
    **kwargs,
) -> LocalizableResNet:
    model = LocalizableResNet(block, layers, **kwargs)
    if weights is not None:
        state_dict = weights.get_state_dict(progress=progress)
        del state_dict["fc.weight"]
        del state_dict["fc.bias"]
        model.load_state_dict(state_dict, strict=True)

    return model


def _clipresnet(
    layers: list[int],
    weights: Literal["RN50"] | None,
    **kwargs,
) -> LocalizableCLIPResNet:
    model = CLIPResNet(layers, **kwargs)
    if weights is not None:
        import clip
        clip_model, _ = clip.load(weights, device="cpu")
        state_dict = clip_model.visual.state_dict()
        model.load_state_dict(state_dict, strict=True)

    return model


def _localizable_clipresnet(
    layers: list[int],
    weights: Literal["RN50"] | None,
    **kwargs,
) -> LocalizableCLIPResNet:
    model = LocalizableCLIPResNet(layers, **kwargs)
    if weights is not None:
        import clip
        clip_model, _ = clip.load(weights, device="cpu")
        state_dict = clip_model.visual.state_dict()
        del state_dict["attnpool.positional_embedding"]
        del state_dict["attnpool.k_proj.weight"]
        del state_dict["attnpool.k_proj.bias"]
        del state_dict["attnpool.q_proj.weight"]
        del state_dict["attnpool.q_proj.bias"]
        del state_dict["attnpool.v_proj.weight"]
        del state_dict["attnpool.v_proj.bias"]
        del state_dict["attnpool.c_proj.weight"]
        del state_dict["attnpool.c_proj.bias"]
        model.load_state_dict(state_dict, strict=True)

    return model


def _ptcvresnet(
    name: Literal["resnet18_cub"],
    pretrained: bool = True,
    **kwargs
) -> PTCVResNet:
    model = ptcv_get_model(name, pretrained=pretrained)
    # RIBO: some hack to change the class of the model
    assert type(model) == ptcv_resnet.ResNet
    model.__class__ = PTCVResNet
    model._init()
    return model


def _localizable_ptcvresnet(
    name: Literal["resnet18_cub"],
    pretrained: bool = True,
    **kwargs
) -> LocalizablePTCVResNet:
    model = ptcv_get_model(name, pretrained=pretrained)
    # RIBO: some hack to change the class of the model
    assert type(model) == ptcv_resnet.ResNet
    model.__class__ = LocalizablePTCVResNet
    model._localizable_init()
    return model


def resnet18(*, weights=None, progress=True, **kwargs) -> tuple[ResNet, Callable]:
    # before avgpool: [bs, 512, 7, 7]
    # after avgpool: [bs, 512]
    weights: Weights = torch_resnet.ResNet18_Weights.verify(weights)
    return _resnet(torch_resnet.BasicBlock, [2, 2, 2, 2], weights, progress, **kwargs), weights.transforms()


def resnet34(*, weights=None, progress=True, **kwargs) -> tuple[ResNet, Callable]:
    # before avgpool: [bs, 512, 7, 7]
    # after avgpool: [bs, 512]
    weights: Weights = torch_resnet.ResNet34_Weights.verify(weights)
    return _resnet(torch_resnet.BasicBlock, [3, 4, 6, 3], weights, progress, **kwargs), weights.transforms()


def resnet50(*, weights=None, progress=True, **kwargs) -> tuple[ResNet, Callable]:
    # before avgpool: [bs, 2048, 7, 7]
    # after avgpool: [bs, 2048]
    weights: Weights = torch_resnet.ResNet50_Weights.verify(weights)
    return _resnet(torch_resnet.Bottleneck, [3, 4, 6, 3], weights, progress, **kwargs), weights.transforms()


def localizable_resnet18(*, weights=None, progress=True, **kwargs) -> tuple[LocalizableResNet, Callable]:
    # before avgpool: [bs, 512, 7, 7]
    # after avgpool: [bs, 512]
    weights: Weights = torch_resnet.ResNet18_Weights.verify(weights)
    return _localizable_resnet(torch_resnet.BasicBlock, [2, 2, 2, 2], weights, progress, **kwargs), weights.transforms()


def localizable_resnet34(*, weights=None, progress=True, **kwargs) -> tuple[LocalizableResNet, Callable]:
    # before avgpool: [bs, 512, 7, 7]
    # after avgpool: [bs, 512]
    weights: Weights = torch_resnet.ResNet34_Weights.verify(weights)
    return _localizable_resnet(torch_resnet.BasicBlock, [3, 4, 6, 3], weights, progress, **kwargs), weights.transforms()


def localizable_resnet50(*, weights=None, progress=True, **kwargs) -> tuple[LocalizableResNet, Callable]:
    # before avgpool: [bs, 2048, 7, 7]
    # after avgpool: [bs, 2048]
    weights: Weights = torch_resnet.ResNet50_Weights.verify(weights)
    return _localizable_resnet(torch_resnet.Bottleneck, [3, 4, 6, 3], weights, progress, **kwargs), weights.transforms()


def clipresnet50(*, weights=None, **kwargs):
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
    transforms = Compose([
        Resize(224, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(224),
        # _convert_image_to_rgb,
        # ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    # [bs, 2048, 7, 7]
    return _clipresnet([3, 4, 6, 3], weights, **kwargs), transforms


def localizable_clipresnet50(*, weights=None, **kwargs):
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
    transforms = Compose([
        Resize(224, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(224),
        # _convert_image_to_rgb,
        # ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    # [bs, 2048, 7, 7]
    return _localizable_clipresnet([3, 4, 6, 3], weights, **kwargs), transforms


def ptcvresnet18_cub(*, weights=None, **kwargs):
    from torchvision.transforms import Compose, Resize, CenterCrop, Normalize
    transforms = Compose([
        Resize(224),
        CenterCrop(224),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return _ptcvresnet("resnet18_cub", weights == "DEFAULT", **kwargs), transforms


def localizable_ptcvresnet18_cub(*, weights=None, **kwargs):
    from torchvision.transforms import Compose, Resize, CenterCrop, Normalize
    transforms = Compose([
        Resize(224),
        CenterCrop(224),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return _localizable_ptcvresnet("resnet18_cub", weights == "DEFAULT", **kwargs), transforms
