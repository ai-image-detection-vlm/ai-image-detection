"""Image-only detectors: ImageNet-pretrained ResNet-50 and ViT-B/16 with a 2-class head.

Both models are fully fine-tuned (all weights trainable). They see only pixels,
which makes them the baseline the vision-language detectors are compared against.
"""

import torch.nn as nn
from torchvision import models, transforms

# ImageNet statistics; both backbones were pretrained with them.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Return the backbone with its classifier replaced by a 2-output layer (REAL, FAKE)."""
    if name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif name == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        model.heads.head = nn.Linear(model.heads.head.in_features, 2)
    else:
        raise ValueError(f"unknown model {name!r}; expected 'resnet50' or 'vit_b_16'")
    return model


def freeze_backbone(model: nn.Module, name: str) -> list[nn.Parameter]:
    """Freeze every weight except the 2-class head (linear probe); return the trainable ones.

    The pretrained features stay as they are and only a linear classifier is
    learned on top, so the model has far fewer weights it can overfit with.
    Note for ResNet-50: BatchNorm running statistics still update in train
    mode; ViT has LayerNorm only, so its backbone is fully fixed.
    """
    head = model.fc if name == "resnet50" else model.heads.head
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
    return list(head.parameters())


def build_transforms(train: bool) -> transforms.Compose:
    """Tensor conversion + ImageNet normalization on the canonical 224x224 image.

    Training adds only a horizontal flip. Stronger augmentation (blur, color
    jitter, random resized crops) would also change the pixel-level traces a
    generator leaves, which are exactly what the detector has to learn.
    """
    steps = [transforms.RandomHorizontalFlip()] if train else []
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)
