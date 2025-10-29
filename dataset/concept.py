import torch
from PIL import Image
from typing import Callable, Literal, NamedTuple
from torchvision.datasets import VisionDataset
from torchvision.datasets.folder import default_loader

class ConceptSample(NamedTuple):
    path: str
    image: torch.Tensor
    label: int
    concept: torch.Tensor
    keypoint: torch.Tensor | None


class ConceptDataset(VisionDataset):
    def __init__(
        self, *,
        root: str,
        split: Literal["train", "val"],
        transform: Callable[[Image.Image], torch.Tensor],
        target_transform: Callable[[int, torch.Tensor],
                                   tuple[int, torch.Tensor]] | None = None,
        **kwargs
    ) -> None:
        # transfrom (for image samples): PIL.Image -> torch.Tensor
        # target_transform (for class and concept labels): (int, torch.Tensor) -> (int, torch.Tensor)
        # transform and target_transform will be assembled into self.transforms
        super().__init__(root=root, transform=transform, target_transform=target_transform)
        self.split = split
        self._load_dataset(**kwargs)
        self.num_classes = len(self.class_list)
        self.num_concepts = len(self.concept_list)
        assert len(self.paths) == len(self.labels)
        self.num_samples = len(self.paths)
        if self.concept_level == "class":
            # mapping from class to concept
            assert self.concepts.size(0) == self.num_classes
        elif self.concept_level == "sample":
            # mapping from sample to concept
            assert self.concepts.size(0) == self.num_samples
        assert self.concepts.size(1) == self.num_concepts
        # torchvision.set_image_backend('accimage')
        self.loader = default_loader

    def _load_dataset(self, **kwargs) -> None:
        self.class_list: list[str] = None
        self.concept_list: list[str] = None
        self.paths: list[str] = None
        self.labels: list[int] = None
        self.concept_level: Literal["class", "sample"] = None
        self.concepts: torch.Tensor = None
        # self.keypoint_mapping: list[int] = None  # mapping from keypoint to concept
        self.keypoints: torch.Tensor = None  # (num_samples, num_keypoints, 3)
        self.keypoint_to_concept: dict[int, list[int]] = None
        self.concept_to_keypoint: dict[int, list[int]] = None
        raise NotImplementedError

    def __getitem__(self, index: int) -> NamedTuple:
        path = self.paths[index]
        image = self.loader(path) if self.loader else path
        # image = image.convert("RGB")
        label = self.labels[index]
        if self.concept_level == "class":
            concept = self.concepts[label]
        elif self.concept_level == "sample":
            concept = self.concepts[index]
        else:
            raise ValueError
        image, (label, concept) = self.transforms(image, (label, concept))
        if hasattr(self, "keypoints") and self.keypoints is not None:
            # keypoint = self.keypoints[index][self.keypoint_mapping]  # (num_concepts, 2)
            keypoint = self.keypoints[index]  # (num_keypoints, 3)
        else:
            keypoint = torch.zeros(0)
        if type(path) is not str:
            path = f"sample_{index}"
        return ConceptSample(
            path=path,
            image=image,
            label=label,
            concept=concept,
            keypoint=keypoint,
        )

    def __len__(self) -> int:
        return self.num_samples
