"""Exercise 07 - Few-Shot Segmentation Model (SOLUTION)"""

from transformers import AutoModelForSemanticSegmentation


def load_pretrained_segformer(model_name, num_classes):
    return AutoModelForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )


def freeze_encoder(model):
    for param in model.segformer.parameters():
        param.requires_grad = False
    for param in model.decode_head.parameters():
        param.requires_grad = True
    return model


def parameter_summary(model):
    summary = {
        "encoder_total": 0, "encoder_trainable": 0,
        "head_total": 0, "head_trainable": 0,
        "total": 0, "trainable": 0,
    }
    for name, param in model.named_parameters():
        n = param.numel()
        group = "encoder" if name.startswith("segformer.") else "head"
        summary[f"{group}_total"] += n
        summary["total"] += n
        if param.requires_grad:
            summary[f"{group}_trainable"] += n
            summary["trainable"] += n
    return summary


def print_parameter_summary(summary):
    print(f"{'Group':<12} {'Total':>14} {'Trainable':>14}")
    print("-" * 42)
    print(f"{'Encoder':<12} {summary['encoder_total']:>14,} {summary['encoder_trainable']:>14,}")
    print(f"{'Head':<12} {summary['head_total']:>14,} {summary['head_trainable']:>14,}")
    print("-" * 42)
    print(f"{'Total':<12} {summary['total']:>14,} {summary['trainable']:>14,}")
    pct = 100 * summary["trainable"] / summary["total"]
    print(f"\n{pct:.2f}% of parameters are trainable.")
