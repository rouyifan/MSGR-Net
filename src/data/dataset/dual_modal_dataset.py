"""Paired RGB-infrared object detection dataset with YOLO-format labels."""

import copy
import random
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image

from ._dataset import DetDataset
from .._misc import convert_to_tv_tensor
from ...core import register

__all__ = ["PairedYoloDetection"]


@register()
class PairedYoloDetection(DetDataset):
    """Load aligned RGB/IR image pairs that share one YOLO annotation file."""

    __inject__ = ["transforms"]

    def __init__(
        self,
        root: str,
        split: str,
        transforms: Optional[Callable] = None,
        visible_dir: str = "visible",
        infrared_dir: str = "infrared",
        label_dir: str = "labels",
        image_ext: str = ".jpg",
        class_names=None,
        require_labels: bool = True,
    ):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.image_ext = image_ext
        self._transforms = transforms
        self.class_names = class_names or []

        self.visible_root = self._resolve_split_root(self.root / visible_dir, split)
        self.infrared_root = self._resolve_split_root(self.root / infrared_dir, split)
        self.label_root = self._resolve_split_root(self.root / label_dir, split)
        for name, path in (
            ("visible", self.visible_root),
            ("infrared", self.infrared_root),
            ("label", self.label_root),
        ):
            if not path.exists():
                raise FileNotFoundError(f"Paired {name} folder not found: {path}")

        visible_images = {path.stem: path for path in self.visible_root.glob(f"*{image_ext}")}
        infrared_images = {path.stem: path for path in self.infrared_root.glob(f"*{image_ext}")}
        label_files = {path.stem: path for path in self.label_root.glob("*.txt")}
        stems = set(visible_images) & set(infrared_images)
        if require_labels:
            stems &= set(label_files)

        self.samples = [
            {
                "stem": stem,
                "visible": visible_images[stem],
                "infrared": infrared_images[stem],
                "label": label_files.get(stem, self.label_root / f"{stem}.txt"),
            }
            for stem in sorted(stems)
        ]
        if not self.samples:
            raise RuntimeError(
                f"No paired images with extension {image_ext} were found under "
                f"{self.visible_root} and {self.infrared_root}."
            )

    @staticmethod
    def _resolve_split_root(base: Path, split: str) -> Path:
        split_root = base / split
        return split_root if split_root.exists() else base

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        visible, infrared, target = self.load_dual_item(idx)
        if self._transforms is not None:
            torch_state = torch.get_rng_state()
            random_state = random.getstate()
            infrared_target = copy.deepcopy(target)

            visible, target, _ = self._transforms(visible, target, self)
            torch.set_rng_state(torch_state)
            random.setstate(random_state)
            infrared, _, _ = self._transforms(infrared, infrared_target, self)

        return (visible, infrared), target

    def load_item(self, idx):
        visible, _, target = self.load_dual_item(idx)
        return visible, target

    def load_dual_item(self, idx):
        sample = self.samples[idx]
        visible = Image.open(sample["visible"]).convert("RGB")
        infrared = Image.open(sample["infrared"]).convert("RGB")
        if visible.size != infrared.size:
            raise ValueError(
                f"Paired images must have the same size: {sample['visible']} and "
                f"{sample['infrared']}"
            )
        width, height = visible.size

        boxes = []
        labels = []
        if sample["label"].exists():
            for line_number, line in enumerate(sample["label"].read_text().splitlines(), start=1):
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) != 5:
                    raise ValueError(
                        f"Expected YOLO label 'class cx cy w h' at "
                        f"{sample['label']}:{line_number}."
                    )
                cls, cx, cy, box_width, box_height = map(float, parts)
                boxes.append([
                    (cx - box_width * 0.5) * width,
                    (cy - box_height * 0.5) * height,
                    (cx + box_width * 0.5) * width,
                    (cy + box_height * 0.5) * height,
                ])
                labels.append(int(cls))

        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        if boxes.numel() > 0:
            boxes[:, 0::2].clamp_(min=0, max=width)
            boxes[:, 1::2].clamp_(min=0, max=height)
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[keep]
        labels = labels[keep]

        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        stem = sample["stem"]
        image_id = int(stem) if stem.isdigit() else idx
        target = {
            "boxes": convert_to_tv_tensor(boxes, key="boxes", spatial_size=(height, width)),
            "labels": labels,
            "image_id": torch.tensor([image_id]),
            "area": area,
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
            "orig_size": torch.as_tensor([width, height]),
            "idx": torch.tensor([idx]),
        }
        return visible, infrared, target

    def extra_repr(self) -> str:
        return (
            f" root: {self.root}\n split: {self.split}\n"
            f" visible_root: {self.visible_root}\n infrared_root: {self.infrared_root}\n"
            f" label_root: {self.label_root}\n samples: {len(self.samples)}"
        )

    @property
    def categories(self):
        return [{"id": index, "name": name} for index, name in enumerate(self.class_names)]

    @property
    def category2name(self):
        return {category["id"]: category["name"] for category in self.categories}
