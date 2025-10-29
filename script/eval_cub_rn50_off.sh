#!/bin/bash
set -e

export CUDA_VISIBLE_DEVICES=0

python -u eval.py \
    --random_seed 2024 \
    --dataset CUB \
    --crop_size 448 \
    --cub_image_mode full \
    --cub_concept_mode official \
    --backbone localizable_resnet50 \
    --backbone_weights IMAGENET1K_V2 \
    --mask_type gaussian \
    --mask_argmax_mode hard \
    --mask_extra_end 5.0 \
    --classifier masked_cbm \
    --val_batch_size_per_node 128 \
    --num_loader_workers 4 \
    --checkpoint_path pretrained/cub_rn50_off.pth
