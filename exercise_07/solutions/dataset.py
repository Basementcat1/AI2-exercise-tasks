"""Exercise 07 - Few-Shot Segmentation Dataset (SOLUTION)"""

import os
import random

from PIL import Image
from torch.utils.data import Dataset


class PhenoBenchFewShotSegDataset(Dataset):
    def __init__(self, root_dir, transforms=None, num_shots=None, seed=42):
        self.root_dir = root_dir
        self.transforms = transforms
        self.images_dir = os.path.join(root_dir, "images")
        self.masks_dir = os.path.join(root_dir, "masks")

        filenames = sorted([
            f for f in os.listdir(self.images_dir)
            if os.path.isfile(os.path.join(self.images_dir, f))
        ])

        if num_shots is not None:
            rng = random.Random(seed)
            filenames = sorted(rng.sample(filenames, num_shots))

        self.filenames = filenames

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        image = Image.open(os.path.join(self.images_dir, fname)).convert("RGB")
        mask = Image.open(os.path.join(self.masks_dir, fname))

        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        return image, mask
