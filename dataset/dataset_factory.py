from functools import partial
from typing import Literal, Callable, Any
from torchvision import transforms

from dataset.cub import CUB
# from dataset.imagenet import ImageNet
# from dataset.cifar10 import CIFAR10
# from dataset.cifar100 import CIFAR100
# from dataset.places365 import Places365

# Dataset = CUB | ImageNet | CIFAR10 | CIFAR100
Dataset = CUB

_datasets = {
    "CUB": partial(CUB, root="data/CUB_200_2011"),
    # "ImageNet": partial(ImageNet, root="data/ILSVRC"),
    # "CIFAR10": partial(CIFAR10, root="data/CIFAR10"),
    # "CIFAR100": partial(CIFAR100, root="data/CIFAR100"),
    # "Places365": partial(Places365, root="data/places2"),
}


def get_dataset(
    dataset_name: str,
    split: Literal["train", "val"],
    transform: Callable,
    **kwargs
) -> Dataset:
    return _datasets[dataset_name](split=split, transform=transform, **kwargs)


def prepare_dataset_kwargs(args, transform: Callable) -> dict[str, Any]:
    dataset_kwargs = dict()
    dataset_kwargs["transform"] = transform
    if args.dataset == "CUB":
        dataset_kwargs["image_mode"] = args.cub_image_mode
        dataset_kwargs["concept_mode"] = args.cub_concept_mode
        dataset_kwargs["use_augmentor"] = False
    elif args.dataset == "ImageNet":
        dataset_kwargs["concept_mode"] = args.imagenet_concept_mode
    elif args.dataset == "CIFAR10":
        dataset_kwargs["concept_mode"] = args.cifar10_concept_mode
    elif args.dataset == "CIFAR100":
        dataset_kwargs["concept_mode"] = args.cifar100_concept_mode
    elif args.dataset == "Places365":
        dataset_kwargs["concept_mode"] = args.places365_concept_mode
    else:
        raise ValueError

    return dataset_kwargs


def get_default_train_transform(
    crop_size: int,
    mean: tuple[float, ...] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def get_default_val_transform(
    crop_size: int,
    mean: tuple[float, ...] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(crop_size / 0.875)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
