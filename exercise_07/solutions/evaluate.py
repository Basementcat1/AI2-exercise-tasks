"""Exercise 07 - Few-Shot Segmentation Evaluation (SOLUTION)"""

import os
import sys
import argparse

import yaml
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import PhenoBenchFewShotSegDataset
from transforms import get_val_transforms
from model import load_pretrained_segformer
from utils import load_checkpoint

CLASS_NAMES = ["background", "crop", "weed"]


def compute_confusion_matrix(preds, targets, num_classes):
    preds = preds.flatten()
    targets = targets.flatten()
    mask = (targets >= 0) & (targets < num_classes)
    preds = preds[mask]
    targets = targets[mask]
    index = targets * num_classes + preds
    cm = torch.bincount(index, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes).cpu().numpy()


def compute_metrics(confusion_matrix):
    pixel_accuracy = np.diag(confusion_matrix).sum() / confusion_matrix.sum()

    per_class_iou = []
    per_class_dice = []
    for i in range(confusion_matrix.shape[0]):
        tp = confusion_matrix[i, i]
        fp = confusion_matrix[:, i].sum() - tp
        fn = confusion_matrix[i, :].sum() - tp
        denom = tp + fp + fn
        if denom == 0:
            per_class_iou.append(0.0)
            per_class_dice.append(0.0)
        else:
            per_class_iou.append(tp / denom)
            per_class_dice.append(2 * tp / (2 * tp + fp + fn))

    miou = np.mean([v for v in per_class_iou if v > 0])
    mean_dice = np.mean([v for v in per_class_dice if v > 0])

    return {
        "pixel_accuracy": pixel_accuracy,
        "per_class_iou": per_class_iou,
        "miou": miou,
        "per_class_dice": per_class_dice,
        "mean_dice": mean_dice,
    }


def evaluate(model, dataloader, device, num_classes):
    model.eval()
    total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(pixel_values=images)
            logits = F.interpolate(outputs.logits, size=masks.shape[-2:],
                                    mode="bilinear", align_corners=False)
            preds = logits.argmax(dim=1)
            total_cm += compute_confusion_matrix(preds, masks, num_classes)

    return compute_metrics(total_cm)


def print_results(metrics):
    print(f"\nPixel Accuracy: {metrics['pixel_accuracy']:.4f}")
    print(f"mIoU:           {metrics['miou']:.4f}")
    print(f"Mean Dice:      {metrics['mean_dice']:.4f}")
    print(f"\nPer-class results:")
    print(f"  {'Class':<15} {'IoU':>8} {'Dice':>8}")
    print(f"  {'-'*33}")
    for i, name in enumerate(CLASS_NAMES):
        iou = metrics["per_class_iou"][i]
        dice = metrics["per_class_dice"][i]
        print(f"  {name:<15} {iou:>8.4f} {dice:>8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test",
                        choices=["val", "test"],
                        help="Which split to evaluate on (default: test)")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        print("Run training first: python src/train.py --config config.yaml")
        sys.exit(1)

    config = yaml.safe_load(open(args.config))
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    data_root = config["data"]["root_dir"]

    val_dataset = PhenoBenchFewShotSegDataset(
        root_dir=os.path.join(data_root, "val"),
        transforms=get_val_transforms(config["data"]["image_size"]),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["data"]["batch_size"],
        shuffle=False, num_workers=config["data"]["num_workers"],
    )

    model = load_pretrained_segformer(
        config["model"]["name"], config["model"]["num_classes"],
    ).to(device)
    load_checkpoint(args.checkpoint, model)

    print("Running evaluation...")
    metrics = evaluate(model, val_loader, device, config["model"]["num_classes"])
    print_results(metrics)
