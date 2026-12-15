"""Exercise 06 - Segmentation Dataset (SOLUTION)"""

import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class PhenoBenchSegDataset(Dataset):
    LABEL_REMAP = {0: 0, 1: 1, 2: 2, 3: 1, 4: 2}

    def __init__(self, root_dir, transforms=None):
        self.root_dir = root_dir
        self.transforms = transforms
        self.images_dir = os.path.join(root_dir, "images")
        self.masks_dir = os.path.join(root_dir, "masks")
        self.image_files = sorted([
            f for f in os.listdir(self.images_dir)
            if os.path.isfile(os.path.join(self.images_dir, f))
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        fname = self.image_files[idx]
        image = Image.open(os.path.join(self.images_dir, fname)).convert("RGB")
        mask = np.array(Image.open(os.path.join(self.masks_dir, fname)))

        # Remap labels
        remapped = np.zeros_like(mask)
        for src, dst in self.LABEL_REMAP.items():
            remapped[mask == src] = dst
        mask = Image.fromarray(remapped.astype(np.uint8))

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