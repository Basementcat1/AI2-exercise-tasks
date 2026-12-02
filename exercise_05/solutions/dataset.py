"""
Exercise 05 - Detection Dataset (SOLUTION)
"""

import os
import json
from collections import defaultdict

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class PhenoBenchDetectionDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transforms=None):
        self.root_dir = root_dir
        self.transforms = transforms

        with open(annotation_file, "r") as f:
            coco_data = json.load(f)

        self.images = coco_data["images"]
        self.categories = coco_data["categories"]

        self.img_to_anns = defaultdict(list)
        for ann in coco_data["annotations"]:
            self.img_to_anns[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        image_id = img_info["id"]
        file_name = img_info["file_name"]

        img_path = os.path.join(self.root_dir, "images", file_name)
        image = Image.open(img_path).convert("RGB")

        annotations = self.img_to_anns[image_id]

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in annotations:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
            areas.append(ann["area"])
            iscrowd.append(ann.get("iscrowd", 0))

        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])  # or torch.as_tensor(areas, dtype=torch.float32)
            keep = areas > 1.0  # drop boxes with area ≤ 1 pixel
            boxes = boxes[keep]
            labels = labels[keep]
            areas = areas[keep]
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.uint8)[keep]
            target = {
            "boxes": boxes,           # already a tensor from filtering
            "labels": labels,         # already a tensor
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas,            # already a tensor
            "iscrowd": iscrowd,       # already a tensor
            }
        else:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "image_id": torch.tensor([image_id], dtype=torch.int64),
                "area": torch.zeros((0,), dtype=torch.float32),
                "iscrowd": torch.zeros((0,), dtype=torch.uint8),
            }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from transforms import get_train_transforms
    from utils import collate_fn

    data_root = "data/phenobench_256"

    dataset = PhenoBenchDetectionDataset(
        root_dir=os.path.join(data_root, "train"),
        annotation_file=os.path.join(data_root, "annotations", "train.json"),
        transforms=get_train_transforms(),
    )

    print(f"Total images: {len(dataset)}")
    print(f"Categories: {dataset.categories}")

    image, target = dataset[0]
    print(f"\nSample 0:")
    print(f"  Image shape: {image.shape}")
    print(f"  Number of objects: {len(target['boxes'])}")
    print(f"  Boxes shape: {target['boxes'].shape}")
    print(f"  Labels: {target['labels']}")
    print(f"  Image ID: {target['image_id']}")

    loader = DataLoader(dataset, batch_size=2, shuffle=True,
                        num_workers=0, collate_fn=collate_fn)
    images, targets = next(iter(loader))

    print(f"\nBatch:")
    print(f"  Number of images: {len(images)}")
    print(f"  Image 0 shape: {images[0].shape}")
    print(f"  Targets 0 objects: {len(targets[0]['boxes'])}")

    print("\n--- Dataset verified. ---")
