"""Score a VQA detector (BLIP-base or Qwen2-VL-2B) on the shared test set (Synthbuster + RAISE-1k).

Usage (from the repo root):
    python -m src.models.vqa.eval_shared_test --dataset defactify                        # BLIP + LoRA checkpoint
    python -m src.models.vqa.eval_shared_test --dataset defactify --zero-shot            # pretrained BLIP
    python -m src.models.vqa.eval_shared_test --model qwen2_vl_2b --dataset defactify    # Qwen2-VL + LoRA

Reads checkpoints/kaptan__<model>__<dataset>__lora.pt (not needed with
--zero-shot) and writes results/kaptan__<model>__<dataset>__shared_test.json
with overall and per-generator metrics, including ROC-AUC from P(FAKE).

The shared-test images are already canonical (224 px, JPEG q95), so the
loader skips the canonical preprocessing; the model's transform only turns
them into its input tensor.
"""

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from src.common.results import RESULTS_DIR
from src.common.runtime import get_device, set_seed
from src.common.shared_test import load_shared_test, save_shared_test_run

from .models import DETECTOR_NAMES, add_lora, build_detector
from .train import DTYPES, REPO_ROOT, STUDENT, load_lora, predict, resolve_dtype


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=DETECTOR_NAMES, default="blip_vqa_base")
    p.add_argument("--dataset", required=True, help="dataset the checkpoint was trained on")
    p.add_argument("--zero-shot", action="store_true", help="score the pretrained model, no checkpoint")
    p.add_argument("--manifest", type=Path, help="default: $SHARED_TEST_DIR or ~/data/shared_test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--dtype", choices=["auto", *DTYPES], default="auto")
    # Must match the training run, otherwise the checkpoint does not fit and loading fails.
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--max-batches", type=int, help="smoke test only")
    p.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args(argv)

    set_seed(42)
    device = get_device()
    dtype = resolve_dtype(args.dtype, args.model, device)
    model = build_detector(args.model, dtype=dtype)

    if args.zero_shot:
        model_name, ckpt = f"{args.model}_zeroshot", None
    else:
        model_name = args.model
        ckpt = args.checkpoint_dir / f"{STUDENT}__{args.model}__{args.dataset}__lora.pt"
        add_lora(model, r=args.lora_r, alpha=args.lora_alpha)
        load_lora(model, ckpt, device)
    model.to(device)

    ds = load_shared_test(transform=model.make_transform(train=False), manifest_path=args.manifest)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    y_true, y_pred, scores = predict(model, loader, device, args.max_batches)
    generators = ds.generators[: len(y_true)]

    config = {"checkpoint": str(ckpt) if ckpt else None, "zero_shot": args.zero_shot, "n": len(y_true),
              "batch_size": args.batch_size, "dtype": str(dtype).replace("torch.", ""),
              "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "question": model.question}
    path = save_shared_test_run(STUDENT, model_name, args.dataset, y_true, y_pred, generators,
                                config, str(device), results_dir=args.results_dir, scores=scores)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
