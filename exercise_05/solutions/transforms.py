"""
Exercise 05 - Detection Transforms (SOLUTION)
"""

import torch
import torchvision.transforms.functional as F
import random


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target


class Normalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, target):
        image = F.normalize(image, mean=self.mean, std=self.std)
        return image, target


class RandomHorizontalFlip:
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            image = F.hflip(image)

            if isinstance(image, torch.Tensor):
                width = image.shape[-1]
            else:
                width = image.width

            boxes = target["boxes"]
            new_boxes = boxes.clone()
            new_boxes[:, 0] = width - boxes[:, 2]
            new_boxes[:, 2] = width - boxes[:, 0]
            target["boxes"] = new_boxes

        return image, target


class Resize:
    def __init__(self, min_size, max_size=None):
        self.min_size = min_size
        self.max_size = max_size or min_size

    def __call__(self, image, target):
        if isinstance(image, torch.Tensor):
            h, w = image.shape[-2:]
        else:
            w, h = image.size

        scale = self.min_size / min(h, w)
        if self.max_size is not None:
            scale = min(scale, self.max_size / max(h, w))

        new_h = int(h * scale)
        new_w = int(w * scale)

        image = F.resize(image, [new_h, new_w])

        scale_x = new_w / w
        scale_y = new_h / h

        boxes = target["boxes"]
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y
        target["boxes"] = boxes

        target["area"] = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        return image, target


def get_train_transforms():
    return Compose([
        ToTensor(),
        RandomHorizontalFlip(prob=0.5),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms():
    return Compose([
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
