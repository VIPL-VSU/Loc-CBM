import argparse
import random
import sys
import numpy as np
import torch
import torchvision

from loguru import logger
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.dataset_factory import get_dataset, prepare_dataset_kwargs, get_default_val_transform
from model.model_factory import get_backbone, get_model, prepare_backbone_kwargs, prepare_model_kwargs


def parse_args():
    parser = argparse.ArgumentParser()
    # general arguments
    # parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--random_seed", type=int, default=2024)
    parser.add_argument("--deterministic", action="store_true", default=False)

    # dataset arguments
    parser.add_argument(
        "--dataset", choices=["CUB", "ImageNet", "CIFAR10", "CIFAR100", "Places365"], default="CUB")
    parser.add_argument("--crop_size", type=int, default=224)
    parser.add_argument("--cub_image_mode",
                        choices=["full", "bbox"], default="bbox")
    parser.add_argument("--cub_concept_mode",
                        choices=["official", "gpt"], default="official")
    parser.add_argument("--imagenet_concept_mode",
                        choices=["gpt"], default="gpt")
    parser.add_argument("--cifar10_concept_mode",
                        choices=["gpt"], default="gpt")
    parser.add_argument("--cifar100_concept_mode",
                        choices=["gpt"], default="gpt")
    parser.add_argument("--places365_concept_mode",
                        choices=["gpt"], default="gpt")
    parser.add_argument("--random_sample_ratio", type=float, default=None)

    from model.model_factory import _backbones, _model
    # backbone arguments
    parser.add_argument(
        "--backbone", choices=_backbones.keys(), default="masked_resnet34")
    parser.add_argument("--backbone_weights", type=str, default=None)
    parser.add_argument(
        "--mask_type", choices=["icnn", "gaussian"], default="gaussian")
    parser.add_argument("--mask_argmax_mode",
                        choices=["hard", "soft"], default="hard")
    parser.add_argument("--mask_softmax_temp", type=float, default=1000.0)
    parser.add_argument("--mask_extra_end", type=float, default=1.0)

    # classifier arguments
    parser.add_argument(
        "--classifier", choices=_model.keys(), default="cbm")

    # loader arguments
    parser.add_argument("--val_batch_size_per_node", type=int, default=64)
    parser.add_argument("--num_loader_workers", type=int, default=4)

    # checkpoint arguments
    parser.add_argument("--checkpoint_path", type=str, default=None)

    args = parser.parse_args()
    return args


def main(args):
    args.device = torch.device("cuda:0")

    logger.remove()
    logger_format = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>"
    logger.add(sys.stderr, format=logger_format)
    logger.debug(args)

    # set random seed for reproducibility
    # https://pytorch.org/docs/stable/notes/randomness.html
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)

    backbone_kwargs = prepare_backbone_kwargs(args)
    backbone, transform = get_backbone(args.backbone, **backbone_kwargs)
    # we don't use the default transform provided by backbone

    torchvision.set_image_backend("accimage")

    val_transform = get_default_val_transform(crop_size=args.crop_size)
    # val_transform = transform

    dataset_kwargs = prepare_dataset_kwargs(args, val_transform)
    val_dataset = get_dataset(args.dataset, split="val", **dataset_kwargs)

    logger.debug(f"len(val_dataset): {len(val_dataset)}")

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size_per_node,
        shuffle=False,
        num_workers=args.num_loader_workers,
        pin_memory=True,
    )

    logger.debug(f"len(val_loader): {len(val_loader)}")

    model_kwargs = prepare_model_kwargs(args, val_dataset)
    model = get_model(args.classifier, backbone, **model_kwargs)
    model = model.cuda(device=args.device)

    if args.checkpoint_path:
        logger.info(f"load checkpoint from {args.checkpoint_path}")
        state_dict = torch.load(args.checkpoint_path, map_location=args.device)
        state_dict = {k.replace("module.", ""): v for k,
                      v in state_dict.items()}
        model.load_state_dict(state_dict)

    mask_enabled = True

    logger.info("start evaluating")

    # eval
    model.eval()

    n_examples = torch.zeros(
        (), dtype=torch.int, device=args.device, requires_grad=False)
    n_correct = torch.zeros(
        (), dtype=torch.int, device=args.device, requires_grad=False)
    n_batches = torch.zeros(
        (), dtype=torch.int, device=args.device, requires_grad=False)

    pbar = tqdm(val_loader, desc=f"[eval] ")
    for batch_idx, batch in enumerate(pbar):
        # images, labels, concepts = batch
        images = batch.image
        labels = batch.label
        # concepts = batch.concept
        images = images.cuda(device=args.device)
        labels = labels.cuda(device=args.device)
        # concepts = concepts.cuda(device=args.device)
        with torch.no_grad():
            out = model(images, mask_enabled=mask_enabled,
                        extra=args.mask_extra_end)
            # features_out = out.features
            # concepts_out = out.concepts
            logits_out = out.logits
            predicts = torch.argmax(logits_out, dim=1)

            n_examples += images.size(0)
            n_correct += (predicts == labels).sum()
            n_batches += 1

    accuracy = n_correct.item() / n_examples.item()

    logger.info(f"n_examples: {n_examples.item()}")
    logger.info(f"n_correct: {n_correct.item()}")
    logger.info(f"n_batches: {n_batches.item()}")
    logger.info(f"accuracy[eval]: {accuracy}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
