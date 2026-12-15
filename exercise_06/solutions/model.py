"""
Exercise 06 - Segmentation Model Factory
===========================================
CNN and transformer-based segmentation models, all sharing the same API:
    Input:  (B, 3, H, W)
    Output: (B, num_classes, H, W)

Swap models by changing model.name in config.yaml.

CNN models (torchvision):
    "unet", "deeplabv3_resnet50", "fcn_resnet50"

Transformer models (HuggingFace):
    "segformer_b0" — smallest SegFormer, fast, ~3.7M params
    "segformer_b2" — mid-size SegFormer, better accuracy, ~27M params

Note: torchvision models (DeepLabV3, FCN) return a dict {"out": tensor}.
U-Net and SegFormer return a plain tensor. Handle in train/eval:
    if isinstance(output, dict): output = output["out"]

Run this script to verify:
    python src/model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.segmentation as seg_models


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.enc1 = ConvBlock(3, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(512, 1024)

        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(128, 64)

        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d1 = self.up1(b)
        d1 = torch.cat([d1, e4], dim=1)
        d1 = self.dec1(d1)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e3], dim=1)
        d2 = self.dec2(d2)

        d3 = self.up3(d2)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.dec3(d3)

        d4 = self.up4(d3)
        d4 = torch.cat([d4, e1], dim=1)
        d4 = self.dec4(d4)

        return self.final_conv(d4)


# ---------------------------------------------------------------------------
# SegFormer wrapper — adapts HuggingFace API to match the exercise convention
# ---------------------------------------------------------------------------
class SegFormerWrapper(nn.Module):
    """
    Wraps HuggingFace SegFormer so it returns (B, num_classes, H, W) at
    full input resolution — same as U-Net and torchvision models.

    SegFormer natively outputs logits at 1/4 of input resolution. This
    wrapper upsamples them internally so train.py and evaluate.py don't
    need special handling.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        outputs = self.model(pixel_values=pixel_values)
        logits = outputs.logits  # (B, num_classes, H/4, W/4)

        # Upsample to match input resolution
        logits = F.interpolate(
            logits,
            size=pixel_values.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return logits


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def get_segmentation_model(name, num_classes, pretrained=True):
    name = name.lower()

    if name == "unet":
        model = UNet(num_classes=num_classes)

    elif name == "deeplabv3_resnet50":
        weights = "DEFAULT" if pretrained else None
        model = seg_models.deeplabv3_resnet50(weights=weights)
        in_ch = model.classifier[-1].in_channels
        model.classifier[-1] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        if model.aux_classifier is not None:
            in_ch_aux = model.aux_classifier[-1].in_channels
            model.aux_classifier[-1] = nn.Conv2d(in_ch_aux, num_classes, kernel_size=1)

    elif name == "fcn_resnet50":
        weights = "DEFAULT" if pretrained else None
        model = seg_models.fcn_resnet50(weights=weights)
        in_ch = model.classifier[-1].in_channels
        model.classifier[-1] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        if model.aux_classifier is not None:
            in_ch_aux = model.aux_classifier[-1].in_channels
            model.aux_classifier[-1] = nn.Conv2d(in_ch_aux, num_classes, kernel_size=1)

    elif name in ("segformer_b0", "segformer_b2"):
        from transformers import SegformerForSemanticSegmentation

        checkpoints = {
            "segformer_b0": "nvidia/segformer-b0-finetuned-ade-512-512",
            "segformer_b2": "nvidia/segformer-b2-finetuned-ade-512-512",
        }

        if pretrained:
            hf_model = SegformerForSemanticSegmentation.from_pretrained(
                checkpoints[name]
            )
        else:
            from transformers import SegformerConfig
            # Match the architecture of the corresponding checkpoint
            config = SegformerConfig.from_pretrained(checkpoints[name])
            config.num_labels = num_classes
            hf_model = SegformerForSemanticSegmentation(config)

        # Replace the decode head classifier for our num_classes
        # (pretrained model has 150 ADE20K classes)
        in_ch = hf_model.decode_head.classifier.in_channels
        hf_model.decode_head.classifier = nn.Conv2d(in_ch, num_classes, kernel_size=1)

        model = SegFormerWrapper(hf_model)

    else:
        raise ValueError(
            f"Unknown model: '{name}'. Choose from: "
            f"unet, deeplabv3_resnet50, fcn_resnet50, segformer_b0, segformer_b2"
        )

    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    num_classes = 3
    dummy_input = torch.randn(2, 3, 256, 256)

    model_names = ["unet", "deeplabv3_resnet50", "fcn_resnet50",
                   "segformer_b0", "segformer_b2"]

    print(f"{'Model':<22} {'Params':>12} {'Output Shape':>18} {'Type':<15}")
    print("-" * 70)

    for name in model_names:
        model = get_segmentation_model(name, num_classes=num_classes, pretrained=False)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
            if isinstance(output, dict):
                output = output["out"]

        params = count_parameters(model)
        arch_type = "transformer" if "segformer" in name else "CNN"
        print(f"{name:<22} {params:>12,} {str(list(output.shape)):>18} {arch_type:<15}")

        assert output.shape[2:] == dummy_input.shape[2:], \
            f"{name}: output dims {output.shape[2:]} != input {dummy_input.shape[2:]}"

    print("\nAll models (CNN + transformer) output (B, num_classes, H, W) at full resolution.")
    print("\n--- Model verified. ---")
