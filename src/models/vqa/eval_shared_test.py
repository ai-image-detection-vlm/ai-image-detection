"""Score a BLIP-base VQA detector on the shared test set (Synthbuster + RAISE-1k).

Usage (from the repo root):
    python -m src.models.vqa.eval_shared_test --dataset defactify               # LoRA checkpoint from train.py
    python -m src.models.vqa.eval_shared_test --dataset defactify --zero-shot   # pretrained BLIP, no training

Reads checkpoints/kaptan__blip_vqa_base__<dataset>__lora.pt (not needed with
--zero-shot) and writes results/kaptan__<model>__<dataset>__shared_test.json
with overall and per-generator metrics, including ROC-AUC from P(FAKE).

The shared-test images are already canonical (224 px, JPEG q95), so the
loader skips the canonical preprocessing; BlipTransform only resizes them to
BLIP's 384 px input and normalizes them.
"""

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from src.common.results import RESULTS_DIR
from src.common.runtime import get_device, set_seed
from src.common.shared_test import load_shared_test, save_shared_test_run

from .models import BLIPVQADetector, BlipTransform, add_lora
from .train import MODEL, REPO_ROOT, STUDENT, load_lora, predict


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="dataset the checkpoint was trained on")
    p.add_argument("--zero-shot", action="store_true", help="score the pretrained model, no checkpoint")
    p.add_argument("--manifest", type=Path, help="default: $SHARED_TEST_DIR or ~/data/shared_test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    # Must match the training run, otherwise the checkpoint does not fit and loading fails.
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--max-batches", type=int, help="smoke test only")
    p.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args(argv)

    set_seed(42)
    device = get_device()
    model = BLIPVQADetector()

    if args.zero_shot:
        model_name, ckpt = f"{MODEL}_zeroshot", None
    else:
        model_name = MODEL
        ckpt = args.checkpoint_dir / f"{STUDENT}__{MODEL}__{args.dataset}__lora.pt"
        add_lora(model, r=args.lora_r, alpha=args.lora_alpha)
        load_lora(model, ckpt, device)
    model.to(device)

    ds = load_shared_test(transform=BlipTransform(model.processor, train=False), manifest_path=args.manifest)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    y_true, y_pred, scores = predict(model, loader, device, args.max_batches)
    generators = ds.generators[: len(y_true)]

    config = {"checkpoint": str(ckpt) if ckpt else None, "zero_shot": args.zero_shot, "n": len(y_true),
              "batch_size": args.batch_size, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
              "question": "is this image real?"}
    path = save_shared_test_run(STUDENT, model_name, args.dataset, y_true, y_pred, generators,
                                config, str(device), results_dir=args.results_dir, scores=scores)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
