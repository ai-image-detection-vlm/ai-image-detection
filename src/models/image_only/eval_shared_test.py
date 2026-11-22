"""Score a trained image-only checkpoint on the shared test set.

Usage (from the repo root, after train.py has written the checkpoint):
    python -m src.models.image_only.eval_shared_test --model resnet50 --dataset cifake

Reads checkpoints/guney__<model>__<dataset>.pt and writes
results/guney__<model>__<dataset>__shared_test.json.
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.common.results import RESULTS_DIR
from src.common.runtime import get_device, set_seed
from src.common.shared_test import load_shared_test, save_shared_test_run

from .models import build_model, build_transforms
from .train import REPO_ROOT, STUDENT, predict


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["resnet50", "vit_b_16"], required=True)
    p.add_argument("--dataset", required=True, help="dataset the checkpoint was trained on")
    p.add_argument("--manifest", type=Path, help="default: $SHARED_TEST_DIR or ~/data/shared_test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-batches", type=int, help="smoke test only")
    p.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args(argv)

    set_seed(42)
    device = get_device()
    ckpt = args.checkpoint_dir / f"{STUDENT}__{args.model}__{args.dataset}.pt"
    model = build_model(args.model, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to(device)

    ds = load_shared_test(transform=build_transforms(train=False), manifest_path=args.manifest)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    y_true, y_pred = predict(model, loader, device, args.max_batches)
    generators = ds.generators[: len(y_true)]

    config = {"checkpoint": str(ckpt), "n": len(y_true), "batch_size": args.batch_size}
    path = save_shared_test_run(STUDENT, args.model, args.dataset, y_true, y_pred, generators,
                                config, str(device), results_dir=args.results_dir)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
