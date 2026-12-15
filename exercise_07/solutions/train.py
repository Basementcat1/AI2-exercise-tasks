"""Exercise 07 - Few-Shot Finetuning Training Script (SOLUTION)"""

import os
import sys
import argparse

import yaml
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import PhenoBenchFewShotSegDataset
from transforms import get_train_transforms, get_val_transforms
from model import load_pretrained_segformer, freeze_encoder, parameter_summary, print_parameter_summary
from evaluate import evaluate
from utils import set_seed, save_checkpoint


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_one_epoch(model, dataloader, optimizer, device, log_interval=5):
    model.train()
    running_loss = 0.0
    total_samples = 0

    for batch_idx, (images, masks) in enumerate(dataloader):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(pixel_values=images, labels=masks)
        loss = outputs.loss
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

    train_dataset = PhenoBenchFewShotSegDataset(
        root_dir=os.path.join(data_root, "train"),
        transforms=get_train_transforms(image_size),
        num_shots=config["data"]["num_shots"],
        seed=config["seed"],
    )
    val_dataset = PhenoBenchFewShotSegDataset(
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

    print(f"Few-shot train images: {len(train_dataset)} | Val images: {len(val_dataset)}")

    model = load_pretrained_segformer(
        config["model"]["name"], config["model"]["num_classes"],
    )
    if config["model"]["freeze_encoder"]:
        model = freeze_encoder(model)
    model = model.to(device)

    summary = parameter_summary(model)
    print_parameter_summary(summary)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    best_miou = 0.0
    num_epochs = config["training"]["epochs"]

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch [{epoch}/{num_epochs}]")

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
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
    parser = argparse.ArgumentParser(description="Few-shot finetune a segmentation model")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
