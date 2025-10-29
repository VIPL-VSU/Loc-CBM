from __future__ import annotations
from model.resnet import resnet18, resnet34, resnet50, localizable_resnet18, localizable_resnet34, localizable_resnet50
from model.vit import vit_base_patch16, vit_mediumd_patch16, vit_large_patch16, localizable_vit_base_patch16, localizable_vit_mediumd_patch16, localizable_vit_large_patch16
from model.convnext import convnext_base, localizable_convnext_base
from model.cbm import get_cbm, get_masked_cbm
from model.standard import get_standard

from typing import TYPE_CHECKING, Callable, Any
if TYPE_CHECKING:
    from model.lcbm import LCBM
    from model.type import Backbone
    from dataset.concept import ConceptDataset


_backbones = {
    "resnet18": resnet18,
    "resnet34": resnet34,
    "resnet50": resnet50,
    "vit_base_patch16": vit_base_patch16,
    "vit_mediumd_patch16": vit_mediumd_patch16,
    "vit_large_patch16": vit_large_patch16,
    "convnext_base": convnext_base,
    "localizable_resnet18": localizable_resnet18,
    "localizable_resnet34": localizable_resnet34,
    "localizable_resnet50": localizable_resnet50,
    "localizable_vit_base_patch16": localizable_vit_base_patch16,
    "localizable_vit_mediumd_patch16": localizable_vit_mediumd_patch16,
    "localizable_vit_large_patch16": localizable_vit_large_patch16,
    "localizable_convnext_base": localizable_convnext_base,
}

_model = {
    "standard": get_standard,
    "cbm": get_cbm,
    "masked_cbm": get_masked_cbm,
}


def get_backbone(backbone_name: str, weights: str, **kwargs) -> tuple[Backbone, Callable]:
    return _backbones[backbone_name](weights=weights, **kwargs)


def get_model(
    classifier_name: str,
    backbone: Backbone,
    num_classes: int,
    **kwargs
) -> LCBM:
    return _model[classifier_name](
        backbone=backbone,
        num_classes=num_classes,
        **kwargs
    )


def prepare_backbone_kwargs(args) -> dict[str, Any]:
    backbone_kwargs = dict()
    backbone_kwargs["weights"] = args.backbone_weights
    if args.backbone in ["resnet18", "resnet34", "resnet50", "vit_base_patch16", "vit_mediumd_patch16", "vit_large_patch16", "convnext_base", "localizable_vit_base_patch16", "localizable_vit_mediumd_patch16", "localizable_vit_large_patch16", "localizable_convnext_base"]:
        pass
    elif args.backbone in ["localizable_resnet18", "localizable_resnet34", "localizable_resnet50"]:
        backbone_kwargs["crop_size"] = args.crop_size
    else:
        raise ValueError

    return backbone_kwargs


def prepare_model_kwargs(args, dataset: ConceptDataset) -> dict[str, Any]:
    model_kwargs = dict()
    # assert isinstance(dataset, ConceptDataset)
    model_kwargs["num_classes"] = dataset.num_classes
    if args.classifier == "standard":
        pass
    elif args.classifier == "cbm":
        model_kwargs["num_concepts"] = dataset.num_concepts
    elif args.classifier == "masked_cbm":
        model_kwargs["num_concepts"] = dataset.num_concepts
        model_kwargs["mask_type"] = args.mask_type
        model_kwargs["argmax_mode"] = args.mask_argmax_mode
        model_kwargs["softmax_temp"] = args.mask_softmax_temp
    else:
        raise ValueError

    return model_kwargs
