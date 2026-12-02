"""
Exercise 05 - Detection Training Script
==========================================
Training loop for object detection. Key differences from classification:
  - Model computes loss internally (returns loss_dict in train mode).
  - No explicit criterion needed.
  - Validation uses COCO mAP, not simple accuracy.

Usage:
    python src/train.py --config config.yaml
"""

import os
import sys
import argparse

import yaml
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import PhenoBenchDetectionDataset
from transforms import get_train_transforms, get_val_transforms
from model import get_detection_model, count_parameters
from evaluate import evaluate, print_results
from utils import set_seed, collate_fn, save_checkpoint


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_one_epoch(model, dataloader, optimizer, device, log_interval=10):
    """
    Train for one epoch. The model returns a loss dict in training mode.

    Returns:
        float: Average total loss for the epoch.
    """
    model.train()
    running_loss = 0.0
    total_batches = 0

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        total_loss = sum(loss_dict.values())

        optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping — prevents NaN from degenerate boxes or
        # transformer instability. Standard practice for detection training.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

        optimizer.step()

        running_loss += total_loss.item()
        total_batches += 1

        if (batch_idx + 1) % log_interval == 0:
            detail = ", ".join(f"{k}: {v.item():.3f}" for k, v in loss_dict.items())
            print(f"    Batch [{batch_idx + 1}/{len(dataloader)}] "
                  f"Loss: {total_loss.item():.4f} ({detail})")

    avg_loss = running_loss / total_batches
    return avg_loss


def main(config_path):
    config = load_config(config_path)
    print(f"Loaded config from: {config_path}")

    set_seed(config["seed"])
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    log_dir = os.path.join(config["logging"]["log_dir"], config["experiment_name"])
    writer = SummaryWriter(log_dir=log_dir)

    data_root = config["data"]["root_dir"]

    train_dataset = PhenoBenchDetectionDataset(
        root_dir=os.path.join(data_root, "train"),
        annotation_file=os.path.join(data_root, "annotations", "train.json"),
        transforms=get_train_transforms(),
    )
    val_dataset = PhenoBenchDetectionDataset(
        root_dir=os.path.join(data_root, "val"),
        annotation_file=os.path.join(data_root, "annotations", "val.json"),
        transforms=get_val_transforms(),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config["data"]["batch_size"],
        shuffle=True, num_workers=config["data"]["num_workers"],
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["data"]["batch_size"],
        shuffle=False, num_workers=config["data"]["num_workers"],
        collate_fn=collate_fn,
    )

    print(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")

    model = get_detection_model(
        name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    ).to(device)

    print(f"Model: {config['model']['name']} | Params: {count_parameters(model):,}")

    # --- Optimizer ---
    params = [p for p in model.parameters() if p.requires_grad]
    opt_name = config["training"].get("optimizer", "sgd").lower()

    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(
            params,
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
        )
    else:
        optimizer = torch.optim.SGD(
            params,
            lr=config["training"]["learning_rate"],
            momentum=config["training"].get("momentum", 0.9),
            weight_decay=config["training"]["weight_decay"],
        )

    print(f"Optimizer: {opt_name} | LR: {config['training']['learning_rate']}")

    # --- LR Scheduler ---
    num_epochs = config["training"]["epochs"]
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    # --- Training Loop ---
    best_map = 0.0

    for epoch in range(1, num_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch [{epoch}/{num_epochs}] (lr={current_lr:.6f})")

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            log_interval=config["logging"]["log_interval"],
        )
        print(f"  Train Loss: {train_loss:.4f}")

        # Step the scheduler after each epoch
        scheduler.step()

        # Evaluate
        metrics = evaluate(
            model, val_loader, device,
            annotation_file=os.path.join(data_root, "annotations", "val.json"),
        )
        current_map = metrics["ap50_95"]
        ap50 = metrics["ap50"]

        print(f"  Val mAP@[.50:.95]: {current_map:.4f}")
        print(f"  Val AP@.50:        {ap50:.4f}")

        # Log to TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("mAP/val_AP50-95", current_map, epoch)
        writer.add_scalar("mAP/val_AP50", ap50, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        # Save best checkpoint
        if current_map > best_map:
            best_map = current_map
            ckpt_path = os.path.join(
                config["checkpoint"]["save_dir"],
                config["experiment_name"] + "_best.pt",
            )
            save_checkpoint(model, optimizer, epoch, {"mAP": current_map}, ckpt_path)
            print(f"  ✓ Saved best checkpoint (mAP={current_map:.4f})")

    writer.close()
    print(f"\nTraining complete. Best mAP@[.50:.95]: {best_map:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train detection model")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
