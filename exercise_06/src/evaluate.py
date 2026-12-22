"""
Exercise 06 - Segmentation Evaluation
========================================
Compute mIoU, per-class IoU, Dice coefficient, and pixel accuracy.
This file serves two roles:

1. Imported by train.py — called after each epoch on the val set.
2. Run standalone — evaluate a saved checkpoint on the test (or val) set.

Standalone usage:
    python src/evaluate.py --config config.yaml \
        --checkpoint outputs/checkpoints/phenobench_segmentation_best.pt

    python src/evaluate.py --config config.yaml \
        --checkpoint outputs/checkpoints/phenobench_segmentation_best.pt \
        --split val
"""

import os
import sys
import argparse

import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import PhenoBenchSegDataset
from transforms import get_val_transforms
from model import get_segmentation_model
from utils import load_checkpoint


CLASS_NAMES = ["background", "crop", "weed"]


def compute_confusion_matrix(preds, targets, num_classes):
    """
    Build a confusion matrix from predictions and targets.

    Args:
        preds (Tensor): Predicted class indices, shape (B, H, W).
        targets (Tensor): Ground truth class indices, shape (B, H, W).
        num_classes (int): Number of classes.

    Returns:
        ndarray: Shape (num_classes, num_classes). Row = true, Col = predicted.
    """
    # Build the confusion matrix.
    #
    #   Step 1: Flatten both preds and targets to 1D.
    #
    #   Step 2: Filter out pixels where the target is outside [0, num_classes).
    #           Hint: this is the same as keeping only valid pixels for evaluation. Use a boolean mask.
    #
    #   Step 3: Compute a linear index: target * num_classes + pred.
    #           Each (true, predicted) pair maps to a unique position.
    #
    #   Step 4: Use torch.bincount on the index with
    #           minlength=num_classes*num_classes, then reshape to
    #           (num_classes, num_classes). Convert to numpy.

    preds = preds.flatten()
    targets = targets.flatten()

    mask = (targets >= 0) & (targets < num_classes)
    preds = preds[mask]
    targets = targets[mask]

    index = targets * num_classes + preds
    cm = torch.bincount(index, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes).cpu().numpy()
    


def compute_metrics(confusion_matrix):
    """
    Compute segmentation metrics from a confusion matrix.

    Args:
        confusion_matrix (ndarray): Shape (num_classes, num_classes).

    Returns:
        dict: pixel_accuracy, per_class_iou, miou, per_class_dice, mean_dice.
    """
    # Step 1: Pixel accuracy = correctly classified pixels (diagonal)
    #         divided by all pixels.
    pixel_accuracy = np.diag(confusion_matrix).sum() / confusion_matrix.sum()

    # Step 2: Per-class IoU and Dice. Same Jaccard idea as the box IoU in
    #         Ex05, but counted over sets of PIXELS instead of box areas.
    #         For each class i (row = true class, column = predicted class):
    #           TP = pixels of class i predicted as class i  -> cm[i, i]
    #           FP = pixels predicted as i but actually not i -> column i minus TP
    #           FN = pixels of class i predicted as something else -> row i minus TP
    per_class_iou = []
    per_class_dice = []
    present = []   # classes that occur in prediction or ground truth

    for i in range(confusion_matrix.shape[0]):
        tp = confusion_matrix[i, i]
        fp = confusion_matrix[:, i].sum() - tp
        fn = confusion_matrix[i, :].sum() - tp
        denom = tp + fp + fn

        if denom == 0:
            # Class absent from both prediction and ground truth
            per_class_iou.append(0.0)
            per_class_dice.append(0.0)
        else:
            #iou = None # TODO: Remove "None" and compute the IoU from tp, fp and fn (see README section 5) 
            iou = tp / denom
            per_class_iou.append(iou)
            per_class_dice.append(2 * tp / (2 * tp + fp + fn))
            present.append(i)

    # Step 3: mIoU / mean Dice = mean over all classes that are present.
    #         A class the model never predicts (IoU = 0) still counts and
    #         pulls the mean down — that is exactly why mIoU catches a model
    #         that ignores the rare weed class while pixel accuracy does not.
    miou = np.mean([per_class_iou[i] for i in present]) if present else 0.0
    mean_dice = np.mean([per_class_dice[i] for i in present]) if present else 0.0

    return {
        "pixel_accuracy": pixel_accuracy,
        "per_class_iou": per_class_iou,
        "miou": miou,
        "per_class_dice": per_class_dice,
        "mean_dice": mean_dice,
    }


def evaluate(model, dataloader, device, num_classes):
    """
    Run evaluation on a dataset split.

    Called by train.py (val set) and standalone mode (test or val set).
    Does not know or care which split — just evaluates whatever
    dataloader it receives.

    Args:
        model: Segmentation model.
        dataloader: DataLoader for the split to evaluate.
        device: torch.device.
        num_classes (int): Number of classes.

    Returns:
        dict: Metric results from compute_metrics().
    """
    model.eval()
    total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    # Accumulate one confusion matrix over all batches, then compute the
    # metrics once at the end.
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            output = model(images)
            if isinstance(output, dict):
                output = output["out"]

            # Turn the per-class scores (B, num_classes, H, W) into one
            # predicted class per pixel (B, H, W). Unlike detection, there is
            # no confidence ranking or box matching — just take the best class.
            #preds = None # TODO: Remove "None" and take the argmax over the class dimension (dim=1) of output
            preds = output.argmax(dim=1)
            total_cm += compute_confusion_matrix(preds, masks, num_classes)

    return compute_metrics(total_cm)


def print_results(metrics, split="val"):
    """Pretty-print evaluation results."""
    print(f"\n  [{split.upper()}] Results:")
    print(f"  Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")
    print(f"  mIoU:           {metrics['miou']:.4f}")
    print(f"  Mean Dice:      {metrics['mean_dice']:.4f}")

    print(f"\n  Per-class results:")
    print(f"  {'Class':<15} {'IoU':>8} {'Dice':>8}")
    print(f"  {'-'*33}")
    for i, name in enumerate(CLASS_NAMES):
        iou = metrics["per_class_iou"][i]
        dice = metrics["per_class_dice"][i]
        print(f"  {name:<15} {iou:>8.4f} {dice:>8.4f}")


# ===========================================================================
# Standalone evaluation
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate segmentation model")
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

    dataset = PhenoBenchSegDataset(
        root_dir=os.path.join(data_root, args.split),
        transforms=get_val_transforms(config["data"]["image_size"]),
    )
    dataloader = DataLoader(
        dataset, batch_size=config["data"]["batch_size"],
        shuffle=False, num_workers=config["data"]["num_workers"],
    )

    model = get_segmentation_model(
        name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    ).to(device)

    ckpt = load_checkpoint(args.checkpoint, model)
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")
    print(f"Evaluating on {args.split} set ({len(dataset)} images)...")

    metrics = evaluate(model, dataloader, device, config["model"]["num_classes"])
    print_results(metrics, split=args.split)
