# Loc-CBM
official codes for our BMVC 2025 paper (Catch Your Concepts: A Flexible Concept Locator for Interpretable Visual Recognition)

## Environment

Python 3.10 & PyTorch 2.1 with CUDA.

1. Use conda to install a virtual environment. The following steps have been tested on Miniconda3.

```bash
conda create -n loc-cbm python=3.10
conda activate loc-cbm
conda install -c conda-forge accimage
pip install -r requirements.txt
```

# Dataset Preparation
## CUB-200-2011

1. Unzip the CUB-200-2011 dataset to `data/CUB_200_2011`.
2. Download `cub_generated_concepts.tar.gz` [here](https://github.com/VIPL-VSU/Loc-CBM/releases/tag/v1-download), unzip it and rename as `generated_concepts`, and place it in `data/CUB_200_2011`.
3. Once completed, the directory should look like:

```
- data
  - CUB_200_2011
    - attributes
      - ...
    - generated_concepts
      - gpt4omini.npy
      - gpt4omini.txt
    - images
      - ...
    - parts
      - ...
    - attributes.txt
    - bounding_boxes.txt
    - classes.txt
    - image_class_labels.txt
    - images.txt
    - README
    - train_test_split.txt
```

## Model Weights Preparation

1. Download the required .pth checkpoint [cub_rn50_gpt.pth](https://github.com/VIPL-VSU/Loc-CBM/releases/tag/v1-download) or [cub_rn50_off.pth](https://github.com/VIPL-VSU/Loc-CBM/releases/tag/v1-download), and place it in `pretrained`.

# Evaulation

1. run the corresponding script in `script/`; for example,

```bash
bash script/eval_cub_rn50_gpt.sh
```

## Training

🔧 The current repository is an initial preview. More code is currently under preparation. Stay tuned!

## Citation

```
Wan, Q., Wang, R., Gao, C. & Chen, X. (2025). Catch Your Concepts: A Flexible Concept Locator for Interpretable Visual Recognition. In 36th British Machine Vision Conference 2025, {BMVC} 2025, Sheffield, UK, November 24-27, 2025.
```

```
@inproceedings{wan2025catch,
  author={Qiyang Wan and Ruiping Wang and Chengzhi Gao and Xilin Chen},
  title={Catch Your Concepts: A Flexible Concept Locator for Interpretable Visual Recognition},
  booktitle={36th British Machine Vision Conference 2025, {BMVC} 2025, Sheffield, UK, November 24-27, 2025},
  publisher={BMVA},
  year={2025}
} 
```
