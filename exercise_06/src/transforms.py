"""
Exercise 06 - Segmentation Transforms
========================================
Transforms must apply spatial operations (flip, resize) to BOTH image and
mask. Color augmentations (jitter, normalize) apply to image ONLY.
Mask resizing MUST use nearest-neighbor interpolation.

Run this script to verify:
    python src/transforms.py
"""

import torch
import numpy as np
import torchvision.transforms.functional as F
import random


class Compose:
    """Chain multiple segmentation transforms."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class ToTensor:
    """Convert PIL image to tensor and mask to long tensor."""

    def __call__(self, image, mask):
        # Step 1: Convert the image. F.to_tensor() scales pixels to [0, 1]
        #         and reorders to (C, H, W).
        image = F.to_tensor(image)

        # Step 2: Convert the mask. The mask holds class indices (0, 1, 2),
        #         NOT brightness values — F.to_tensor() would scale them to
        #         [0, 1] and destroy the labels. Go via numpy instead and use
        #         dtype int64 (CrossEntropyLoss expects long targets).
        #mask = None # TODO: Remove "None" and convert the mask with torch.as_tensor(np.array(mask), dtype=...)
        if isinstance(mask, torch.Tensor):
            mask.unsqueeze(0)
            mask = F.rezize(mask, self.size, interpolation = F.InterpolationMode.NEAREST)
            mask = mask.squeeze(0)
        else:
            mask = torch.as_tensor(np.array(mask), dtype=torch.int64)

        return image, mask


class Normalize:
    """Normalize image only. Mask is unchanged."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, mask):
        image = F.normalize(image, mean=self.mean, std=self.std)
        return image, mask


class Resize:
    """Resize both image and mask to the given size."""

    def __init__(self, size):
        self.size = (size, size) if isinstance(size, int) else size

    def __call__(self, image, mask):
        # Step 1: Resize the image with the default (bilinear) interpolation.
        image = F.resize(image, self.size)

        # Step 2: Resize the mask with NEAREST interpolation. Bilinear would
        #         average neighboring class indices and create invalid values
        #         (e.g. 0.5 between background and crop).
        #mask = None # TODO: Remove "None" and resize the mask like the image, but pass interpolation=F.InterpolationMode.NEAREST
        mask = F.resize(mask, self.size, interpolation=F.InterpolationMode.NEAREST)

        return image, mask


class RandomHorizontalFlip:
    """Flip both image and mask horizontally."""

    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, mask):
        # In Ex05 you had to mirror the box x-coordinates after flipping.
        # For segmentation no coordinate math is needed — the mask is an
        # image too, so we simply flip it the same way as the image. The
        # class indices stay the same; only their positions change.
        if random.random() < self.prob:
            image = F.hflip(image)
            mask = F.hflip(mask)

        return image, mask


class RandomVerticalFlip:
    """Flip both image and mask vertically."""

    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, mask):
        # Same pattern as RandomHorizontalFlip, using F.vflip().
        if random.random() < self.prob:
            #image = None # TODO: Remove "None" and flip the image vertically
            image = F.vflip(image)
            #mask = None # TODO: Remove "None" and flip the mask vertically
            mask = F.vflip(mask)

        return image, mask


class ColorJitter:
    """Apply color jitter to the image ONLY. Mask is unchanged."""

    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
        from torchvision import transforms
        self.jitter = transforms.ColorJitter(
            brightness=brightness, contrast=contrast,
            saturation=saturation, hue=hue,
        )

    def __call__(self, image, mask):
        # Color changes only make sense for the image. The mask holds class
        # indices, so it must stay untouched.
        image = self.jitter(image)
        return image, mask


def get_train_transforms(image_size):
    """Training transforms with augmentation."""
    return Compose([
        Resize(image_size),
        RandomHorizontalFlip(prob=0.5),
        RandomVerticalFlip(prob=0.5),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(image_size):
    """Validation transforms — deterministic."""
    return Compose([
        Resize(image_size),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ===========================================================================
# Verification
# ===========================================================================
if __name__ == "__main__":
    from PIL import Image

    size = 256
    dummy_img = Image.new("RGB", (512, 512), color=(100, 150, 200))
    dummy_mask = Image.fromarray(np.random.choice([0, 1, 2], size=(512, 512)).astype(np.uint8))

    print(f"Original image size: {dummy_img.size}")
    print(f"Original mask size: {dummy_mask.size}")
    print(f"Unique mask values (before): {np.unique(np.array(dummy_mask))}")

    train_tf = get_train_transforms(size)
    img_out, mask_out = train_tf(dummy_img.copy(), dummy_mask.copy())

    print(f"\nAfter train transforms:")
    print(f"  Image shape: {img_out.shape}")
    print(f"  Mask shape: {mask_out.shape}")
    print(f"  Mask dtype: {mask_out.dtype}")
    print(f"  Unique mask values: {torch.unique(mask_out).tolist()}")

    val_tf = get_val_transforms(size)
    img_out, mask_out = val_tf(dummy_img.copy(), dummy_mask.copy())

    print(f"\nAfter val transforms:")
    print(f"  Image shape: {img_out.shape}")
    print(f"  Mask shape: {mask_out.shape}")
    print(f"  Unique mask values: {torch.unique(mask_out).tolist()}")

    print("\n--- Transforms verified. ---")
