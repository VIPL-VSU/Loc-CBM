import numpy as np
import os
import torch
from typing import Literal

from dataset.concept import ConceptDataset


class CUB(ConceptDataset):
    def _load_dataset(
        self, *,
        image_mode: Literal["full", "bbox"],
        concept_mode: Literal["official", "gpt"],
        use_augmentor: bool = True,
        **kwargs,
    ) -> None:

        with open(os.path.join(self.root, "classes.txt"), "r", encoding="utf-8") as fp:
            self.class_list = [line.strip().split()[1]
                               for line in fp.readlines()]

        if use_augmentor:
            raise NotImplementedError  # do not support augmentor anymore

        else:
            assert image_mode == "full"  # bbox mode without augmentation has not been supported
            with open(os.path.join(self.root, "train_test_split.txt"), "r", encoding="utf-8") as fp:
                train_test_split = dict([line.strip().split()
                                        for line in fp.readlines()])

            with open(os.path.join(self.root, "images.txt"), "r", encoding="utf-8") as fp:
                image_paths = dict([line.strip().split()
                                   for line in fp.readlines()])

            with open(os.path.join(self.root, "image_class_labels.txt"), "r", encoding="utf-8") as fp:
                image_class_labels = dict(
                    [line.strip().split() for line in fp.readlines()])

        # with open(os.path.join(self.root, "parts/normalized_part_locs.npy"), "rb") as fp:
        #     keypoints = torch.tensor(np.load(fp))

        # with open(os.path.join(self.root, "parts/concept_to_keypoint.txt"), "r", encoding="utf-8") as fp:
        #     concept_to_keypoint = dict([line.strip().split(maxsplit=1) for line in fp.readlines()])

        # self.concept_to_keypoint = {int(k) - 1: [int(x) - 1 for x in v.strip().split()] for k, v in concept_to_keypoint.items()}

        # with open(os.path.join(self.root, "parts/keypoint_to_concept.txt"), "r", encoding="utf-8") as fp:
        #     keypoint_to_concept = dict([line.strip().split(maxsplit=1) for line in fp.readlines()])

        # self.keypoint_to_concept = {int(k) - 1: [int(x) - 1 for x in v.strip().split()] for k, v in keypoint_to_concept.items()}

        if self.split == "train":
            split_symbol = "1"
        elif self.split == "val":
            split_symbol = "0"
        else:
            raise ValueError

        selected_ids = [image_id for image_id, image_split in train_test_split.items(
        ) if image_split == split_symbol]

        self.paths = []
        self.labels = []
        # self.keypoints = []
        self.keypoints = None
        for image_id in selected_ids:
            if use_augmentor:
                self.paths.append(image_paths[image_id])
            else:
                self.paths.append(os.path.join(
                    self.root, f"images/{image_paths[image_id]}"))
            self.labels.append(int(image_class_labels[image_id]) - 1)
            # self.keypoints.append(keypoints[int(image_id) - 1])

        if concept_mode == "official":
            with open(os.path.join(self.root, "attributes.txt"), "r", encoding="utf-8") as fp:
                self.concept_list = [line.strip().split()[1]
                                     for line in fp.readlines()]

            with open(os.path.join(self.root, "attributes/class_attribute_labels_continuous.txt"), "r", encoding="utf-8") as fp:
                self.concepts = torch.tensor(
                    [[float(x) / 100 for x in line.strip().split()] for line in fp.readlines()])

            self.concept_level = "class"

        elif concept_mode == "gpt":
            with open(os.path.join(self.root, "generated_concepts/gpt4omini.txt"), "r", encoding="utf-8") as fp:
                self.concept_list = [line.strip() for line in fp.readlines()]

            self.concepts = torch.tensor(np.load(os.path.join(self.root, "generated_concepts/gpt4omini.npy")))
            self.concept_level = "class"

        else:
            raise ValueError
