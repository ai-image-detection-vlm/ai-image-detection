"""Score a trained image-only checkpoint on the shared test set.

Usage (from the repo root, after train.py has written the checkpoint):
    python -m src.models.image_only.eval_shared_test --model resnet50 --dataset cifake

Reads checkpoints/guney__<model>__<dataset>.pt and writes
results/guney__<model>__<dataset>__shared_test.json.

JPEG robustness: --jpeg-quality 50 re-compresses every shared-test image at
quality 50 before scoring and writes ..._shared_test_jpeg50.json instead. The
images are stored at quality 95, so lower qualities remove more of the fine
pixel traces; a detector that relies on them loses accuracy as quality drops.
"""

import argparse
import io
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from src.common.results import RESULTS_DIR
from src.common.runtime import get_device, set_seed
from src.common.shared_test import SPLIT_NAME, load_shared_test, save_shared_test_run

from .models import build_model, build_transforms
from .train import REPO_ROOT, STUDENT, predict, run_label


class JpegRecompress:
    """PIL -> PIL: save as JPEG at `quality` and decode again."""

    def __init__(self, quality: int):
        if not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be 1-100")
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["resnet50", "vit_b_16"], required=True)
    p.add_argument("--dataset", required=True, help="dataset the checkpoint was trained on")
    p.add_argument("--tag", help="same --tag as the training run (probe, seed1, ...)")
    p.add_argument("--manifest", type=Path, help="default: $SHARED_TEST_DIR or ~/data/shared_test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--jpeg-quality", type=int, help="re-compress images at this JPEG quality first")
    p.add_argument("--max-batches", type=int, help="smoke test only")
    p.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args(argv)

    set_seed(42)
    device = get_device()
    run_name = run_label(args.model, args.tag)
    ckpt = args.checkpoint_dir / f"{STUDENT}__{run_name}__{args.dataset}.pt"
    model = build_model(args.model, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to(device)

    transform = build_transforms(train=False)
    split = SPLIT_NAME
    if args.jpeg_quality is not None:
        transform = transforms.Compose([JpegRecompress(args.jpeg_quality), transform])
        split = f"{SPLIT_NAME}_jpeg{args.jpeg_quality}"
    ds = load_shared_test(transform=transform, manifest_path=args.manifest)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    y_true, y_pred, scores = predict(model, loader, device, args.max_batches)
    generators = ds.generators[: len(y_true)]

    config = {"checkpoint": str(ckpt), "n": len(y_true), "batch_size": args.batch_size,
              "jpeg_quality": args.jpeg_quality}
    path = save_shared_test_run(STUDENT, run_name, args.dataset, y_true, y_pred, generators,
                                config, str(device), results_dir=args.results_dir, scores=scores,
                                split=split)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
