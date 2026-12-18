"""CLIP / SigLIP frozen-image-encoder + trained linear probe, for the shared detection benchmark.

Run from the repository ROOT, for example:
    python -m src.models.clip.train_linear_probe \
        --model clip --dataset ai_vs_human --manifest /path/to/manifest.csv --pilot

This module intentionally uses the group's shared dataset, split, metric, runtime
and result APIs. It does not modify src/common. The image encoder is frozen.

Important: this is an IMAGE-ONLY linear probe using pretrained VLM features.
It does not consume text prompts; multimodal experiments are separate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from src.common.data import FolderDataset, ManifestDataset
from src.common.metrics import evaluate
from src.common.results import save_run
from src.common.runtime import get_device, set_seed
from src.common.splits import get_or_create_split


MODEL_IDS = {
    "clip": "openai/clip-vit-base-patch16",
    "siglip": "google/siglip-base-patch16-224",
}
CACHE_ROOT = Path.home() / ".cache" / "ai_image_detection_stu2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_IDS), required=True)
    parser.add_argument("--dataset", required=True, help="Stable dataset key, e.g. ai_vs_human")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Folder with REAL/ and FAKE/ folders")
    source.add_argument("--manifest", type=Path, help="CSV: path,label,generator")
    test = parser.add_mutually_exclusive_group()
    test.add_argument("--test-root", type=Path, help="Labeled official-test folder, if available")
    test.add_argument("--test-manifest", type=Path, help="Labeled official-test manifest, if available")
    parser.add_argument("--batch-size", type=int, default=8, help="Image feature extraction batch size")
    parser.add_argument("--epochs", type=int, default=30, help="Linear head training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Linear head learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--pilot", action="store_true", help="Small capped split; stored OUTSIDE git repo")
    parser.add_argument("--refresh-features", action="store_true", help="Ignore any previous cached features")
    return parser.parse_args()


def make_dataset(root: Path | None, manifest: Path | None, transform):
    if manifest is not None:
        manifest = manifest.expanduser()
        if not manifest.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest}")
        return ManifestDataset(manifest.expanduser(), transform=transform)
    if root is not None:
        root = root.expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"Folder not found: {root}")
        return FolderDataset(root.expanduser(), transform=transform)
    raise ValueError("Pass --root or --manifest")


def load_encoder(name: str, device: torch.device):
    """Return a frozen Hugging Face model and image-only processor callable."""
    from transformers import AutoImageProcessor, CLIPModel, SiglipModel

    model_id = MODEL_IDS[name]
    # Image processors need no tokenizer: this is *image-only* linear probing.
    processor = AutoImageProcessor.from_pretrained(model_id)
    # Canonical transform has already performed spatial resizing / cropping.
    # Apply ONLY the pretrained model's expected pixel scaling/normalization.
    if hasattr(processor, "do_resize"):
        processor.do_resize = False
    if hasattr(processor, "do_center_crop"):
        processor.do_center_crop = False
    model_class = CLIPModel if name == "clip" else SiglipModel
    encoder = model_class.from_pretrained(model_id).to(device).eval()
    encoder.requires_grad_(False)

    def transform(image):
        values = processor(images=image, return_tensors="pt")["pixel_values"]
        return values.squeeze(0)

    return encoder, transform


def _tensor_from_features(output) -> torch.Tensor:
    """Handle older/newer Transformers APIs without assuming tensor-only output."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "pooler_output"):
        item = getattr(output, attr, None)
        if isinstance(item, torch.Tensor):
            return item
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unexpected get_image_features() return: {type(output)!r}")


def _cache_path(model: str, dataset: str, part: str, source: str, labels, indices) -> Path:
    """Cache features outside repo. Use --refresh-features if source files change."""
    h = hashlib.sha256()
    h.update(json.dumps({"model": model, "dataset": dataset, "part": part,
                         "source": source, "preprocess": "group-default-224-jpeg95"},
                        sort_keys=True).encode())
    # Detect changes in order, labels and split index sequence.
    h.update(bytes(int(labels[i]) for i in indices))
    for index in indices:
        h.update(int(index).to_bytes(8, "little", signed=False))
    digest = h.hexdigest()[:24]
    return CACHE_ROOT / "features" / f"{model}_{dataset}_{part}_{digest}.pt"


def extract_features(encoder, dataset, indices, device, batch_size, cache_file, fresh=False):
    if cache_file.exists() and not fresh:
        obj = torch.load(cache_file, map_location="cpu", weights_only=True)
        print(f"Loaded cached embeddings: {cache_file.name}")
        return obj["x"], obj["y"]

    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    xs, ys = [], []
    for n, (pixels, labels) in enumerate(loader, start=1):
        with torch.inference_mode():
            result = encoder.get_image_features(pixel_values=pixels.to(device))
            embeddings = _tensor_from_features(result)
            embeddings = embeddings.flatten(start_dim=1).float()
            embeddings = nn.functional.normalize(embeddings, dim=-1)
        xs.append(embeddings.cpu())
        ys.append(labels.long().cpu())
        if n % 25 == 0:
            print(f"  Embedding batches: {n}/{len(loader)}", flush=True)
    if not xs:
        raise ValueError("Empty split; no feature vectors extracted")
    x, y = torch.cat(xs), torch.cat(ys)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": x, "y": y}, cache_file)
    print(f"Saved {len(y)} embeddings ({x.shape[1]} dimensions) to {cache_file}")
    return x, y


def fit_probe(x_train, y_train, x_val, y_val, epochs, lr, weight_decay):
    """Train only a linear layer on CPU; image encoder never receives gradients."""
    head = nn.Linear(x_train.shape[1], 2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=256, shuffle=True)

    best_f1 = float("-inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        head.train()
        running = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x), y)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(y)
        head.eval()
        with torch.inference_mode():
            pred = head(x_val).argmax(dim=-1).tolist()
        stats = evaluate(y_val.tolist(), pred)
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={running/len(y_train):.4f} "
              f"| val_acc={stats['accuracy']:.4f} | val_f1={stats['f1']:.4f}")
        if stats["f1"] > best_f1:
            best_f1 = stats["f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(head.state_dict())
    assert best_state is not None
    head.load_state_dict(best_state)
    return head, best_epoch, best_f1


def main():
    args = parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError("--batch-size and --epochs must be >= 1")
    set_seed(42)
    device = torch.device(get_device())
    print(f"Device: {device} | Model: {MODEL_IDS[args.model]}")
    encoder, transform = load_encoder(args.model, device)
    train_dataset = make_dataset(args.root, args.manifest, transform)
    test_dataset = (
        make_dataset(args.test_root, args.test_manifest, transform)
        if args.test_root is not None or args.test_manifest is not None
        else None
    )
    if set(train_dataset.labels) != {0, 1}:
        raise ValueError("Training set needs both classes 0=REAL, 1=FAKE")
    source = str((args.manifest or args.root).expanduser().resolve())
    test_source = str((args.test_manifest or args.test_root).expanduser().resolve()) if test_dataset else source
    print(f"Data: {len(train_dataset)} training-pool images; "
          f"official labeled test: {len(test_dataset) if test_dataset else 'none'}")

    if args.pilot:
        split_dir = CACHE_ROOT / "pilot_splits"
        limits = {"max_train_per_class": 50, "max_test_per_class": 20}
        key = f"{args.dataset}_pilot_{args.model}"
    else:
        split_dir = None  # keep the team's committed, shared splits
        limits = {}
        key = args.dataset

    kw = {"official_test_labels": test_dataset.labels if test_dataset else None, **limits}
    if split_dir is not None:
        kw["splits_dir"] = split_dir
    indices = get_or_create_split(key, train_dataset.labels, **kw)
    print("Split sizes:", {k: len(v) for k, v in indices.items()})
    if min(map(len, indices.values())) == 0:
        raise ValueError("One split is empty. Supply a larger labeled dataset")

    features = {}
    for part in ("train", "val", "test"):
        ds = test_dataset if part == "test" and test_dataset else train_dataset
        part_source = test_source if part == "test" and test_dataset else source
        cache_path = _cache_path(args.model, key, part, part_source, ds.labels, indices[part])
        features[part] = extract_features(encoder, ds, indices[part], device,
                                          args.batch_size, cache_path,
                                          fresh=args.refresh_features)
    del encoder
    if device.type == "mps":
        torch.mps.empty_cache()

    head, best_epoch, best_val_f1 = fit_probe(*features["train"], *features["val"],
                                             epochs=args.epochs, lr=args.lr,
                                             weight_decay=args.weight_decay)
    xt, yt = features["test"]
    head.eval()
    with torch.inference_mode():
        preds = head(xt).argmax(dim=1).tolist()
    stats = evaluate(yt.tolist(), preds)
    print("TEST metrics:", json.dumps(stats, indent=2))

    # Keep checkpoint outside the repo; only experiment JSON goes into results/.
    ckpt_dir = CACHE_ROOT / "heads"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.model}_{key}.pt"
    torch.save({"state_dict": head.state_dict(), "feature_dim": xt.shape[1],
                "pretrained_model": MODEL_IDS[args.model], "dataset": args.dataset}, ckpt_path)
    config = {
        "pretrained_id": MODEL_IDS[args.model], "method": "frozen_image_encoder_linear_probe",
        "seed": 42, "batch_size_features": args.batch_size,
        "epochs": args.epochs, "learning_rate": args.lr,
        "weight_decay": args.weight_decay, "best_epoch": best_epoch,
        "best_val_f1": best_val_f1, "pilot": args.pilot,
        "train_size": len(indices["train"]), "val_size": len(indices["val"]),
        "test_size": len(indices["test"]), "dataset_source_type": "manifest" if args.manifest else "folder",
        "cache_path": str(CACHE_ROOT),
    }
    if args.pilot:
        print(f"PILOT ONLY: do not report as one of the four final training runs. Head: {ckpt_path}")
    else:
        result_path = save_run(student="stu2", model=args.model,
                               dataset=args.dataset, split="test", metrics=stats,
                               config=config, device=str(device))
        print(f"Run JSON: {result_path}")
    print(f"Saved trained linear head outside repo: {ckpt_path}")


if __name__ == "__main__":
    main()
