"""Optional CMPE460 STU2 ablation: CLIP/SigLIP frozen image + caption features.

Use the exact same splits and image feature pipeline as train_linear_probe.py.
Only the new text features and a new linear classifier are trained/evaluated.
Example:
    python -m src.models.clip.train_multimodal_probe \
      --model clip --dataset elsa_d3_final24k \
      --manifest ~/data/elsa_d3_final24k/manifest_train_pool.csv \
      --test-manifest ~/data/elsa_d3_final24k/manifest_test.csv \
      --epochs 20 --lr 0.01
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from src.common.metrics import evaluate
from src.common.results import save_run
from src.common.runtime import get_device, set_seed
from src.common.splits import get_or_create_split
from src.models.clip.train_linear_probe import (
    CACHE_ROOT,
    MODEL_IDS,
    _cache_path,
    extract_features,
    fit_probe,
    load_encoder,
    make_dataset,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=sorted(MODEL_IDS), required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--test-manifest", type=Path)
    p.add_argument("--mode", choices=["image_text", "text_only"], default="image_text")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--text-batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--refresh-features", action="store_true")
    return p.parse_args()


def read_captions(manifest: Path, dataset):
    with manifest.expanduser().open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "caption" not in reader.fieldnames:
            raise ValueError(f"Missing caption column in {manifest}")
        rows = list(reader)
    if len(rows) != len(dataset):
        raise ValueError(f"CSV rows ({len(rows)}) != dataset samples ({len(dataset)}); cannot align captions")
    csv_labels = [int(row["label"]) for row in rows]
    if csv_labels != list(dataset.labels):
        raise ValueError("Manifest label order differs from dataset label order; refusing to mix features")
    captions = [(row.get("caption") or "").strip() for row in rows]
    blanks = sum(not c for c in captions)
    if blanks:
        print(f"Warning: {blanks} empty captions in {manifest}")
    return captions


def as_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("text_embeds", "pooler_output"):
        value = getattr(output, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unrecognized text feature output type: {type(output)!r}")


def text_cache_path(model_name, dataset_key, part, source, captions, indices):
    h = hashlib.sha256()
    h.update(json.dumps({"model": model_name, "dataset": dataset_key,
                         "part": part, "source": source, "method": "text-v1-maxlength"},
                        sort_keys=True).encode())
    for idx in indices:
        h.update(str(idx).encode())
        h.update(b"\0")
        h.update(captions[idx].encode("utf-8"))
        h.update(b"\0")
    return CACHE_ROOT / "features" / f"{model_name}_{dataset_key}_{part}_text_{h.hexdigest()[:24]}.pt"


def extract_text_features(model, tokenizer, captions, indices, name, device, batch_size, cache, refresh):
    if cache.exists() and not refresh:
        obj = torch.load(cache, map_location="cpu", weights_only=True)
        print(f"Loaded cached text embeddings: {cache.name}")
        return obj["x"]

    max_length = 77 if name == "clip" else 64
    xs = []
    for start in range(0, len(indices), batch_size):
        batch_captions = [captions[i] for i in indices[start:start + batch_size]]
        toks = tokenizer(batch_captions, padding="max_length", truncation=True,
                         max_length=max_length, return_tensors="pt")
        kwargs = {"input_ids": toks["input_ids"].to(device)}
        if "attention_mask" in toks:
            kwargs["attention_mask"] = toks["attention_mask"].to(device)
        with torch.inference_mode():
            raw = model.get_text_features(**kwargs)
            emb = as_tensor(raw).flatten(start_dim=1).float()
            emb = nn.functional.normalize(emb, dim=-1)
        xs.append(emb.cpu())
        if (start // batch_size + 1) % 20 == 0:
            print(f"  Text batches: {start // batch_size + 1}/{(len(indices) + batch_size - 1) // batch_size}", flush=True)
    if not xs:
        raise ValueError("Cannot extract text features from an empty split")
    x = torch.cat(xs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": x}, cache)
    print(f"Saved {len(x)} text embeddings ({x.shape[1]} dimensions) to {cache}")
    return x


def main():
    args = parse_args()
    if min(args.batch_size, args.text_batch_size, args.epochs) < 1:
        raise ValueError("Batch sizes and epochs must be >= 1")
    set_seed(42)
    device = torch.device(get_device())
    from transformers import AutoTokenizer

    print(f"Device: {device} | Model: {MODEL_IDS[args.model]} | Mode: {args.mode}")
    model, transform = load_encoder(args.model, device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_IDS[args.model])

    train_manifest = args.manifest.expanduser().resolve()
    test_manifest = args.test_manifest.expanduser().resolve() if args.test_manifest else None
    train_dataset = make_dataset(None, train_manifest, transform)
    test_dataset = make_dataset(None, test_manifest, transform) if test_manifest else None
    train_captions = read_captions(train_manifest, train_dataset)
    test_captions = read_captions(test_manifest, test_dataset) if test_dataset else None
    if set(train_dataset.labels) != {0, 1}:
        raise ValueError("Training manifest requires 0=REAL and 1=FAKE")

    if args.pilot:
        key = f"{args.dataset}_multimodal_pilot_{args.model}"
        split_kw = {"splits_dir": CACHE_ROOT / "pilot_splits",
                    "max_train_per_class": 50, "max_test_per_class": 20}
    else:
        key = args.dataset  # reuse the exact final split saved by image-only experiments
        split_kw = {}
    splits = get_or_create_split(
        key, train_dataset.labels,
        official_test_labels=test_dataset.labels if test_dataset else None,
        **split_kw,
    )
    print("Split sizes:", {part: len(ids) for part, ids in splits.items()})
    if any(len(ids) == 0 for ids in splits.values()):
        raise ValueError("An empty split was created")

    features = {}
    for part in ("train", "val", "test"):
        indices = splits[part]
        is_test = part == "test" and test_dataset is not None
        ds = test_dataset if is_test else train_dataset
        source = str(test_manifest if is_test else train_manifest)
        captions = test_captions if is_test else train_captions

        text_path = text_cache_path(args.model, key, part, source, captions, indices)
        text_x = extract_text_features(model, tokenizer, captions, indices,
                                       args.model, device, args.text_batch_size,
                                       text_path, args.refresh_features)
        if args.mode == "text_only":
            x = text_x
            y = torch.tensor([int(ds.labels[i]) for i in indices], dtype=torch.long)
        else:
            image_path = _cache_path(args.model, key, part, source, ds.labels, indices)
            image_x, y = extract_features(model, ds, indices, device, args.batch_size,
                                          image_path, fresh=args.refresh_features)
            if len(image_x) != len(text_x):
                raise ValueError("Image/text feature counts differ")
            x = torch.cat((image_x, text_x), dim=1)
        features[part] = (x, y)
        print(f"{part}: {len(y)} samples; feature dimension={x.shape[1]}")

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    head, best_epoch, best_val_f1 = fit_probe(
        *features["train"], *features["val"],
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
    )
    xt, yt = features["test"]
    head.eval()
    with torch.inference_mode():
        preds = head(xt).argmax(dim=1).tolist()
    stats = evaluate(yt.tolist(), preds)
    print("TEST metrics:", json.dumps(stats, indent=2))

    ckpt_dir = CACHE_ROOT / ("pilot_heads" if args.pilot else "heads")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{args.model}_{args.dataset}_{args.mode}.pt"
    torch.save({"state_dict": head.state_dict(), "feature_dim": xt.shape[1],
                "pretrained_model": MODEL_IDS[args.model], "dataset": args.dataset,
                "method": args.mode}, ckpt)
    if args.pilot:
        print(f"PILOT ONLY (not a final result). Head: {ckpt}")
    else:
        config = {
            "method": f"frozen_image_text_ablation_{args.mode}_linear_probe",
            "pretrained_id": MODEL_IDS[args.model],
            "dataset": args.dataset, "seed": 42,
            "image_batch_size": args.batch_size, "text_batch_size": args.text_batch_size,
            "epochs": args.epochs, "learning_rate": args.lr,
            "weight_decay": args.weight_decay, "best_epoch": best_epoch,
            "best_val_f1": best_val_f1, "feature_dim": xt.shape[1],
            "train_size": len(splits["train"]),
            "val_size": len(splits["val"]), "test_size": len(splits["test"]),
            "caption_field": "caption", "text_only": args.mode == "text_only",
            "test_manifest": str(test_manifest) if test_manifest else None,
        }
        result_path = save_run(student="stu2", model=f"{args.model}_{args.mode}",
                               dataset=args.dataset, split="test", metrics=stats,
                               config=config, device=str(device))
        print(f"Run JSON: {result_path}")
    print(f"Saved trained linear head outside repo: {ckpt}")


if __name__ == "__main__":
    main()
