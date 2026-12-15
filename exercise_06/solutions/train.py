"""Exercise 06 - Segmentation Training Script (SOLUTION)"""

import os
import sys
import argparse

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import PhenoBenchSegDataset
from transforms import get_train_transforms, get_val_transforms
from model import get_segmentation_model, count_parameters
from evaluate import evaluate, print_results
from utils import set_seed, save_checkpoint


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_one_epoch(model, dataloader, criterion, optimizer, device, log_interval=10):
    model.train()
    running_loss = 0.0
    total_samples = 0

    for batch_idx, (images, masks) in enumerate(dataloader):
        images = images.to(device)
        masks = masks.to(device)

        output = model(images)
        if isinstance(output, dict):
            output = output["out"]

        loss = criterion(output, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

        if (batch_idx + 1) % log_interval == 0:
            print(f"    Batch [{batch_idx + 1}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f}")

    return running_loss / total_samples


def main(config_path):
    config = load_config(config_path)
    print(f"Loaded config from: {config_path}")

    set_seed(config["seed"])
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    log_dir = os.path.join(config["logging"]["log_dir"], config["experiment_name"])
    writer = SummaryWriter(log_dir=log_dir)

    data_root = config["data"]["root_dir"]
    image_size = config["data"]["image_size"]

    train_dataset = PhenoBenchSegDataset(
        root_dir=os.path.join(data_root, "train"),
        transforms=get_train_transforms(image_size),
    )
    val_dataset = PhenoBenchSegDataset(
        root_dir=os.path.join(data_root, "val"),
        transforms=get_val_transforms(image_size),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config["data"]["batch_size"],
        shuffle=True, num_workers=config["data"]["num_workers"],
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["data"]["batch_size"],
        shuffle=False, num_workers=config["data"]["num_workers"],
    )

    print(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")

    model = get_segmentation_model(
        name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    ).to(device)

    print(f"Model: {config['model']['name']} | Params: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    best_miou = 0.0
    num_epochs = config["training"]["epochs"]

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch [{epoch}/{num_epochs}]")

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            log_interval=config["logging"]["log_interval"],
        )
        print(f"  Train Loss: {train_loss:.4f}")

        metrics = evaluate(model, val_loader, device, config["model"]["num_classes"])
        current_miou = metrics["miou"]

        print(f"  Val mIoU:    {current_miou:.4f}")
        print(f"  Val Px Acc:  {metrics['pixel_accuracy']:.4f}")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("mIoU/val", current_miou, epoch)
        writer.add_scalar("PixelAcc/val", metrics["pixel_accuracy"], epoch)

        if current_miou > best_miou:
            best_miou = current_miou
            ckpt_path = os.path.join(
                config["checkpoint"]["save_dir"],
                config["experiment_name"] + "_best.pt",
            )
            save_checkpoint(model, optimizer, epoch,
                            {"miou": current_miou}, ckpt_path)
            print(f"  ✓ Saved best checkpoint (mIoU={current_miou:.4f})")

    writer.close()
    print(f"\nTraining complete. Best mIoU: {best_miou:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train segmentation model")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
