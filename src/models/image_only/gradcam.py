"""Grad-CAM heat maps: which image regions push a checkpoint towards FAKE.

Usage (from the repo root):
    python -m src.models.image_only.gradcam --model resnet50 --dataset tiny_genimage

Writes results/figures/gradcam__<model>__<dataset>.png: a grid with, for each
shared-test group (real + every generator), a few random images (seed 42), each
shown next to its heat map, with the model's P(FAKE) above it.

How Grad-CAM works (Selvaraju et al., 2017):
    1. run the image forward and keep the feature map A of one layer
       (shape: channels x height x width)
    2. backpropagate the FAKE logit to that layer: gradient dFAKE/dA
    3. weight of channel k = mean of its gradient over all positions
    4. map = ReLU(sum_k weight_k * A_k), upsampled to the image size
Red regions are where the features that raise the FAKE score are active.

Layer choice:
    ResNet-50: output of layer4, the last convolutional stage (7x7 grid).
    ViT-B/16: input norm (ln_1) of the last encoder block, patch tokens reshaped
    to 14x14. The output of the last block cannot be used: only the class token
    reaches the classifier there, so the patch tokens get zero gradient.

Uses only PIL and numpy for drawing, so no plotting library is needed.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.common.labels import FAKE
from src.common.results import RESULTS_DIR
from src.common.shared_test import load_shared_test

from .models import build_model, build_transforms
from .train import REPO_ROOT, STUDENT, run_label

TILE = 224


def target_layer(model: torch.nn.Module, name: str) -> torch.nn.Module:
    return model.layer4 if name == "resnet50" else model.encoder.layers[-1].ln_1


def to_grid(acts: torch.Tensor, name: str) -> torch.Tensor:
    """Feature map as (batch, channels, h, w)."""
    if name == "resnet50":
        return acts
    patches = acts[:, 1:, :]  # drop the class token: (B, 196, 768)
    side = int(patches.shape[1] ** 0.5)
    return patches.transpose(1, 2).reshape(acts.shape[0], -1, side, side)


def grad_cam(model, name: str, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return (heat maps in [0, 1] of shape (B, 224, 224), P(FAKE) per image)."""
    store = {}

    def hook(_module, _inp, out):
        out.retain_grad()
        store["acts"] = out

    handle = target_layer(model, name).register_forward_hook(hook)
    try:
        model.zero_grad()
        logits = model(images)
        logits[:, FAKE].sum().backward()  # images are independent, so a sum backprops each one
    finally:
        handle.remove()

    acts = to_grid(store["acts"], name)
    grads = to_grid(store["acts"].grad, name)
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(TILE, TILE), mode="bilinear", align_corners=False)
    cam = cam.squeeze(1)
    peak = cam.flatten(1).max(dim=1).values.clamp_min(1e-8)
    cam = cam / peak[:, None, None]
    probs = logits.softmax(dim=1)[:, FAKE]
    return cam.detach().cpu().numpy(), probs.detach().cpu().numpy()


def heat_colors(cam: np.ndarray) -> np.ndarray:
    """Blue (0) -> green -> red (1), as uint8 RGB."""
    r = np.clip(2 * cam - 0.5, 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - 2 * cam, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.5) -> Image.Image:
    return Image.blend(img.convert("RGB"), Image.fromarray(heat_colors(cam)), alpha)


def pick_indices(generators: list[str], per_group: int, seed: int = 42) -> list[tuple[str, list[int]]]:
    rng = random.Random(seed)
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(generators):
        by_group.setdefault(g, []).append(i)
    order = ["real"] + sorted(g for g in by_group if g != "real")
    return [(g, sorted(rng.sample(by_group[g], min(per_group, len(by_group[g]))))) for g in order]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["resnet50", "vit_b_16"], required=True)
    p.add_argument("--dataset", required=True, help="dataset the checkpoint was trained on")
    p.add_argument("--tag")
    p.add_argument("--per-group", type=int, default=3)
    p.add_argument("--device", default="cpu", help="cpu keeps the GPU free for training")
    p.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)

    run_name = run_label(args.model, args.tag)
    ckpt = args.checkpoint_dir / f"{STUDENT}__{run_name}__{args.dataset}.pt"
    model = build_model(args.model, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to(args.device).eval()

    raw = load_shared_test()  # no transform: PIL images for drawing
    tensor_tf = build_transforms(train=False)
    groups = pick_indices(raw.generators, args.per_group)

    pad, label_h = 4, 16
    cols = 2 * args.per_group
    canvas = Image.new("RGB", (120 + cols * (TILE + pad), len(groups) * (TILE + label_h + pad)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (group, indices) in enumerate(groups):
        imgs = [raw[i][0] for i in indices]
        batch = torch.stack([tensor_tf(im) for im in imgs]).to(args.device)
        cams, probs = grad_cam(model, args.model, batch)
        y = row * (TILE + label_h + pad)
        draw.text((4, y + TILE // 2), group, fill="black")
        for k, (im, cam, prob) in enumerate(zip(imgs, cams, probs)):
            x = 120 + 2 * k * (TILE + pad)
            draw.text((x, y), f"P(FAKE)={prob:.2f}", fill="black")
            canvas.paste(im, (x, y + label_h))
            canvas.paste(overlay(im, cam), (x + TILE + pad, y + label_h))

    out = args.out or RESULTS_DIR / "figures" / f"gradcam__{run_name}__{args.dataset}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
