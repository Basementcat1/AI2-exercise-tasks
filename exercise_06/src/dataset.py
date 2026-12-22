"""
Exercise 06 - Segmentation Dataset
=====================================
Returns (image, mask) pairs. Unlike detection, no custom collate_fn
needed — all masks have the same shape after resizing.

Run this script to verify:
    python src/dataset.py
"""

import os
import numpy as np

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class PhenoBenchSegDataset(Dataset):
    """
    Semantic segmentation dataset for PhenoBench.

    Args:
        root_dir (str): Path to split folder (e.g. 'data/phenobench_256/train').
        transforms (callable, optional): Joint transforms for (image, mask).
    """

    # The original PhenoBench masks have 5 classes. We merge them into 3:
    # 0 = background, 1 = crop, 2 = weed (3 → crop, 4 → weed).
    LABEL_REMAP = {0: 0, 1: 1, 2: 2, 3: 1, 4: 2}

    def __init__(self, root_dir, transforms=None):
        self.root_dir = root_dir
        self.transforms = transforms

        # Unlike Ex05, there is no annotation JSON file. Every image in
        # images/ has a mask with the SAME filename in masks/ — the mask
        # image IS the annotation.
        self.images_dir = os.path.join(root_dir, "images")
        self.masks_dir = os.path.join(root_dir, "masks")
        self.filenames = sorted([
            f for f in os.listdir(self.images_dir)
            if os.path.isfile(os.path.join(self.images_dir, f))
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        """
        Load one image-mask pair.

        Returns:
            image: Tensor (C, H, W) after transforms.
            mask: Long tensor (H, W) with class indices after transforms.
        """
        # Step 1: Get the filename for this index.
        file_name = self.filenames[idx]

        # Step 2: Load the image with PIL and convert to RGB.
        image = Image.open(os.path.join(self.images_dir, file_name)).convert("RGB")

        # Step 3: Load the mask. It is a single-channel image where each
        #         pixel value is a class index — so do NOT convert it to RGB.
        mask_path = os.path.join(self.masks_dir, file_name)
        #mask = None # TODO: Remove "None", open the mask with Image.open(mask_path) and wrap it in np.array(). Do NOT call .convert("RGB")!
        mask = np.array(Image.open(mask_path))

        # Step 3b: Remap the 5 original classes to our 3 classes (given).
        remapped = np.zeros_like(mask)
        for src, dst in self.LABEL_REMAP.items():
            remapped[mask == src] = dst
        mask = Image.fromarray(remapped.astype(np.uint8))

        # Step 4: Apply the joint transforms. Note: image AND mask go in
        #         together, so spatial transforms (flip, resize) can be
        #         applied to both in the same way.
        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        return image, mask


# ===========================================================================
# Verification
# ===========================================================================
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from transforms import get_train_transforms

    data_root = "data/phenobench_256"

    dataset = PhenoBenchSegDataset(
        root_dir=os.path.join(data_root, "train"),
        transforms=get_train_transforms(256),
    )

    print(f"Total images: {len(dataset)}")

    image, mask = dataset[0]
    print(f"\nSample 0:")
    print(f"  Image shape: {image.shape}")
    print(f"  Mask shape: {mask.shape}")
    print(f"  Mask dtype: {mask.dtype}")
    print(f"  Unique mask values: {torch.unique(mask).tolist()}")

    for cls_id, cls_name in enumerate(["background", "crop", "weed"]):
        count = (mask == cls_id).sum().item()
        total = mask.numel()
        print(f"  {cls_name}: {count} pixels ({100 * count / total:.1f}%)")

    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    images, masks = next(iter(loader))
    print(f"\nBatch:")
    print(f"  Images shape: {images.shape}")
    print(f"  Masks shape: {masks.shape}")

    print("\n--- Dataset verified. ---")
