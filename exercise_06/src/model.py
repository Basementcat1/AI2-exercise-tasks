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
    """Two 3x3 Conv-BN-ReLU layers. Given fully implemented."""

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
    """
    U-Net for semantic segmentation.

    Architecture:
        Encoder: 4 blocks (3→64→128→256→512) with MaxPool2d between
        Bottleneck: 512→1024
        Decoder: 4 blocks with ConvTranspose2d + skip connections
        Head: 1×1 Conv → num_classes
    """

    def __init__(self, num_classes=3):
        super().__init__()

        # --- Encoder (given) ---
        # Same idea as a classification CNN backbone: Conv blocks that
        # increase the channels, with MaxPool2d(2) between them.
        self.enc1 = ConvBlock(3, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.pool = nn.MaxPool2d(2)   # shared, no learnable params

        # --- Bottleneck (given) ---
        self.bottleneck = ConvBlock(512, 1024)

        # --- Decoder ---
        # Each stage: ConvTranspose2d (doubles H and W, halves channels),
        # then the result is CONCATENATED with the matching encoder output
        # (skip connection), then a ConvBlock.
        #
        # Because of the concatenation, the ConvBlock input has DOUBLE the
        # channels of the up-conv output. Stage 1 as an example:
        #   up1 outputs 512 channels + 512 channels from enc4 = 1024 into dec1.
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(1024, 512)

        # TODO: Replace "None" in dec2, dec3 and dec4 with the correct number
        #       of INPUT channels (up-conv output + skip channels).
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        #self.dec2 = ConvBlock(None, 256)
        self.dec2 = ConvBlock(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        #self.dec3 = ConvBlock(None, 128)
        self.dec3 = ConvBlock(256, 128)

        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        #self.dec4 = ConvBlock(None, 64)
        self.dec4 = ConvBlock(128, 64)

        # --- Head (given) ---
        # A 1x1 conv turns the 64 features of every pixel into num_classes
        # scores per pixel — a classifier applied at every pixel location.
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        """
        Forward pass with skip connections.
        Returns (B, num_classes, H, W).
        """
        # Encoder (given): save each ConvBlock output BEFORE pooling —
        # these saved tensors (e1..e4) are the skip connections.
        e1 = self.enc1(x)                  # (B,   64, H,    W)
        e2 = self.enc2(self.pool(e1))      # (B,  128, H/2,  W/2)
        e3 = self.enc3(self.pool(e2))      # (B,  256, H/4,  W/4)
        e4 = self.enc4(self.pool(e3))      # (B,  512, H/8,  W/8)

        # Bottleneck (given)
        b = self.bottleneck(self.pool(e4)) # (B, 1024, H/16, W/16)

        # Decoder: upsample -> concatenate with the matching skip -> ConvBlock.
        # Skips pair in REVERSE order (e4 first, e1 last), because the
        # decoder climbs back up in resolution and the concatenated tensors
        # must have the same H and W.
        d1 = self.up1(b)
        d1 = torch.cat([d1, e4], dim=1)    # concatenate along channels
        d1 = self.dec1(d1)                 # (B, 512, H/8, W/8)

        d2 = self.up2(d1)
        #d2 = None # TODO: Remove "None" and concatenate d2 with the matching skip connection (see stage 1)
        d2 = torch.cat([d2, e3], dim=1)
        d2 = self.dec2(d2)                 # (B, 256, H/4, W/4)

        d3 = self.up3(d2)
        #d3 = None # TODO: Remove "None" and concatenate d3 with the matching skip connection
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.dec3(d3)                 # (B, 128, H/2, W/2)

        d4 = self.up4(d3)
        #d4 = None # TODO: Remove "None" and concatenate d4 with the matching skip connection
        d4 = torch.cat([d4, e1], dim=1)
        d4 = self.dec4(d4)                 # (B,  64, H,   W)

        return self.final_conv(d4)         # (B, num_classes, H, W)


# ---------------------------------------------------------------------------
# SegFormer wrapper (given) — adapts HuggingFace API to exercise convention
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
    """
    Factory function for segmentation models.

    All models return (B, num_classes, H, W) tensors directly,
    EXCEPT torchvision models (DeepLabV3, FCN) which return a dict.
    Handle with: if isinstance(output, dict): output = output["out"]

    Args:
        name (str): Model identifier from config.yaml.
        num_classes (int): Number of output classes.
        pretrained (bool): Load pretrained weights (ignored for unet).

    Returns:
        nn.Module: Segmentation model.
    """
    name = name.lower()

    if name == "unet":
        model = UNet(num_classes=num_classes)

    elif name == "deeplabv3_resnet50":
        # Pretrained DeepLabV3 predicts 21 classes. Replace the last layer
        # of its classifier (a 1x1 Conv2d) so it predicts num_classes.
        weights = "DEFAULT" if pretrained else None
        model = seg_models.deeplabv3_resnet50(weights=weights)
        in_channels = model.classifier[-1].in_channels
        model.classifier[-1] = nn.Conv2d(in_channels, num_classes, kernel_size=1)

        # The auxiliary classifier only exists for pretrained weights.
        if model.aux_classifier is not None:
            in_channels_aux = model.aux_classifier[-1].in_channels
            model.aux_classifier[-1] = nn.Conv2d(in_channels_aux, num_classes, kernel_size=1)

    elif name == "fcn_resnet50":
        # TODO: Remove "None" in the lines below. Same pattern as DeepLabV3,
        #       but load the model with seg_models.fcn_resnet50().
        #weights = None
        weights = "DEFAULT" if pretrained else None
        #model = None
        model = seg_models.fcn_resnet50(weights=weights)
        #in_channels = None
        in_channels = model.classifier[-1].in_channels
        model.classifier[-1] = nn.Conv2d(in_channels, num_classes, kernel_size=1)

        if model.aux_classifier is not None:
            in_channels_aux = model.aux_classifier[-1].in_channels
            model.aux_classifier[-1] = nn.Conv2d(in_channels_aux, num_classes, kernel_size=1)

    elif name in ("segformer_b0", "segformer_b2"):
        # Transformer-based segmentation (given). See README Part I.
        from transformers import SegformerForSemanticSegmentation, SegformerConfig

        checkpoints = {
            "segformer_b0": "nvidia/segformer-b0-finetuned-ade-512-512",
            "segformer_b2": "nvidia/segformer-b2-finetuned-ade-512-512",
        }

        if pretrained:
            hf_model = SegformerForSemanticSegmentation.from_pretrained(checkpoints[name])
        else:
            # Same architecture as the checkpoint, but randomly initialized
            config = SegformerConfig.from_pretrained(checkpoints[name])
            config.num_labels = num_classes
            hf_model = SegformerForSemanticSegmentation(config)

        # The pretrained head predicts 150 ADE20K classes -> replace it.
        in_channels = hf_model.decode_head.classifier.in_channels
        hf_model.decode_head.classifier = nn.Conv2d(in_channels, num_classes, kernel_size=1)

        # Wrap so the output is upsampled to full input resolution.
        model = SegFormerWrapper(hf_model)

    else:
        raise ValueError(
            f"Unknown model: '{name}'. Choose from: "
            f"unet, deeplabv3_resnet50, fcn_resnet50, segformer_b0, segformer_b2"
        )

    return model


def count_parameters(model):
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ===========================================================================
# Verification
# ===========================================================================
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
