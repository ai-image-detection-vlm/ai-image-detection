"""Evaluate the four STU2 IMAGE-ONLY CLIP/SigLIP linear probes on the shared test.

Run from the repository root (no retraining):

    python -m src.models.clip.eval_shared_test --check-heads
    python -m src.models.clip.eval_shared_test --model clip --dataset ai_vs_human_final24k
    python -m src.models.clip.eval_shared_test --model siglip --dataset ai_vs_human_final24k
    python -m src.models.clip.eval_shared_test --model clip --dataset elsa_d3_dedup_v1
    python -m src.models.clip.eval_shared_test --model siglip --dataset elsa_d3_dedup_v1

The expected shared test: 9000 FAKE + 999 REAL, already canonical-preprocessed.
The image processor from train_linear_probe disables resize and center crop;
only the encoder's required pixel conversion/normalization is applied.
This evaluator deliberately does NOT evaluate image+text/text-only experiments,
because the shared test has no accompanying training captions.

Full runs save results/stu2__<model>__<dataset>__shared_test.json with macro_f1,
AUC (P[FAKE]) and by_generator metrics using the team's shared_test API.
--max-batches is a smoke test that NEVER writes an official result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.common.runtime import get_device, set_seed
from .train_linear_probe import CACHE_ROOT, MODEL_IDS, _tensor_from_features, load_encoder

STUDENT = "stu2"
DATASETS = ("ai_vs_human_final24k", "elsa_d3_dedup_v1")


def ckpt_path(model: str, dataset: str) -> Path:
    return CACHE_ROOT / "heads" / f"{model}_{dataset}.pt"


def read_head(model: str, dataset: str):
    path = ckpt_path(model, dataset)
    if not path.is_file():
        raise FileNotFoundError(f"Missing linear head: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or not isinstance(obj.get("state_dict"), dict):
        raise ValueError(f"Unexpected checkpoint structure: {path}")
    dim = int(obj["feature_dim"])
    if dim < 1:
        raise ValueError(f"Invalid feature_dim in {path}: {dim}")
    if obj.get("pretrained_model") != MODEL_IDS[model]:
        raise ValueError(
            f"Encoder mismatch in {path}: checkpoint={obj.get('pretrained_model')!r}, "
            f"expected={MODEL_IDS[model]!r}"
        )
    if obj.get("dataset") != dataset:
        raise ValueError(f"Dataset mismatch in {path}: {obj.get('dataset')!r} != {dataset!r}")
    head = nn.Linear(dim, 2)
    head.load_state_dict(obj["state_dict"], strict=True)
    head.eval().requires_grad_(False)
    return path, head, dim


def check_all_heads():
    ok = True
    for dataset in DATASETS:
        for model in MODEL_IDS:
            try:
                path, head, dim = read_head(model, dataset)
                print(f"OK   {model:6} {dataset:22} dim={dim:4} {path}")
            except Exception as e:
                ok = False
                print(f"FAIL {model:6} {dataset:22} {type(e).__name__}: {e}")
    if not ok:
        raise SystemExit("At least one checkpoint is missing or invalid")
    print("All four trained IMAGE-ONLY linear probes are available. No training performed.")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check-heads", action="store_true", help="Verify four saved heads without the ZIP")
    p.add_argument("--rescore-only", action="store_true", help="Only re-score cached predictions; no image inference")
    p.add_argument("--model", choices=sorted(MODEL_IDS))
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--manifest", type=Path, help="shared manifest.csv; else SHARED_TEST_DIR or ~/data/shared_test")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0, help="0 is reliable on Mac/MPS")
    p.add_argument("--max-batches", type=int, help="smoke test only; never writes an official result")
    args = p.parse_args(argv)
    if args.check_heads:
        if args.model or args.dataset or args.max_batches or args.rescore_only:
            p.error("--check-heads cannot be combined with model/dataset/max-batches")
    elif not args.model or not args.dataset:
        p.error("--model and --dataset are required unless --check-heads is given")
    if args.rescore_only and args.max_batches is not None:
        p.error("--rescore-only cannot be used with --max-batches")
    if args.batch_size < 1 or args.num_workers < 0 or (args.max_batches is not None and args.max_batches < 1):
        p.error("--batch-size and --max-batches must be positive, --num-workers nonnegative")
    return args


def _auc(y_true, scores):
    """AUC from average ranks; ties count as 0.5 (same as roc_auc_score)."""
    if len(y_true) != len(scores):
        raise ValueError("AUC inputs differ in length")
    n_pos = sum(int(v) == 1 for v in y_true)
    n_neg = len(y_true) - n_pos
    if not n_pos or not n_neg:
        return None
    pairs = sorted(zip(scores, y_true), key=lambda pair: pair[0])
    pos_rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = ((i + 1) + j) / 2.0
        pos_rank_sum += avg_rank * sum(int(label) == 1 for _, label in pairs[i:j])
        i = j
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _metrics(y_true, y_pred, scores):
    """Binary classification 0=REAL, 1=FAKE, positive class=FAKE."""
    if not (len(y_true) == len(y_pred) == len(scores)) or not y_true:
        raise ValueError("Invalid prediction lengths")
    if not set(y_true).issubset({0, 1}) or not set(y_pred).issubset({0, 1}):
        raise ValueError("Labels must be 0=REAL and 1=FAKE")
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in scores):
        raise ValueError("Scores must be finite P(FAKE) values in [0,1]")
    tp = sum(a == 1 and b == 1 for a, b in zip(y_true, y_pred))
    tn = sum(a == 0 and b == 0 for a, b in zip(y_true, y_pred))
    fp = sum(a == 0 and b == 1 for a, b in zip(y_true, y_pred))
    fn = sum(a == 1 and b == 0 for a, b in zip(y_true, y_pred))
    p1 = tp / (tp + fp) if tp + fp else 0.0
    r1 = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0
    # F1 for class 0 treats REAL as the positive class.
    f1_real = (2 * tn / (2 * tn + fp + fn)) if 2 * tn + fp + fn else 0.0
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": p1,
        "recall": r1,
        "f1": f1,
        "macro_f1": (f1 + f1_real) / 2,
        "auc": _auc(y_true, scores),
        "n": len(y_true),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _by_generator(y_true, y_pred, scores, generators):
    """Each generator's FAKE examples are evaluated vs all 999 common REALs."""
    if len(generators) != len(y_true):
        raise ValueError("Generator list and predictions differ in length")
    real_indices = [i for i, label in enumerate(y_true) if label == 0]
    fake_groups = defaultdict(list)
    for i, (label, generator) in enumerate(zip(y_true, generators)):
        if label == 1:
            fake_groups[str(generator)].append(i)
    if len(fake_groups) != 9:
        raise ValueError(f"Expected 9 fake generators, found {len(fake_groups)}")
    by_generator = {}
    for gen, indices in sorted(fake_groups.items()):
        if len(indices) != 1000:
            raise ValueError(f"Generator {gen!r}: expected 1000 fakes, got {len(indices)}")
        selected = real_indices + indices
        by_generator[gen] = _metrics(
            [y_true[i] for i in selected],
            [y_pred[i] for i in selected],
            [scores[i] for i in selected],
        )
    return by_generator


def _file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pred_cache_path(model, dataset):
    return CACHE_ROOT / "shared_test_predictions" / f"{model}_{dataset}.json"


def _write_prediction_cache(model, dataset, checkpoint, manifest, y_true, y_pred, scores, generators):
    """Store completed inference outside Git so scoring errors never waste 9999 predictions again."""
    path = _pred_cache_path(model, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model, "dataset": dataset,
        "checkpoint_sha256": _file_sha(checkpoint),
        "manifest_sha256": _file_sha(manifest),
        "y_true": y_true, "y_pred": y_pred, "scores": scores,
        "generators": [str(x) for x in generators],
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)
    print(f"Saved inference cache (outside Git): {path}", flush=True)


def _read_prediction_cache(model, dataset, checkpoint, manifest):
    path = _pred_cache_path(model, dataset)
    if not path.is_file():
        raise FileNotFoundError(f"No prediction cache yet: {path}. Run normal shared evaluation once.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["model"] != model or data["dataset"] != dataset:
        raise ValueError("Cache model/dataset mismatch")
    if data["checkpoint_sha256"] != _file_sha(checkpoint):
        raise ValueError("Checkpoint changed since inference; cannot rescore cache")
    if data["manifest_sha256"] != _file_sha(manifest):
        raise ValueError("Manifest changed since inference; cannot rescore cache")
    return data["y_true"], data["y_pred"], data["scores"], data["generators"]


def _save_compat(model, dataset, device, config, y_true, y_pred, scores, generators):
    """No src/common edits: persist metrics via the team's existing save_run API."""
    from src.common.results import save_run
    if len(y_true) != 9999 or Counter(y_true) != {0: 999, 1: 9000}:
        raise ValueError("Refusing to save an incomplete or noncanonical shared-test run")
    overall = _metrics(y_true, y_pred, scores)
    by_generator = _by_generator(y_true, y_pred, scores, generators)
    metrics = {**overall, "by_generator": by_generator}
    output = save_run(student=STUDENT, model=model, dataset=dataset,
                      split="shared_test", metrics=metrics, config=config, device=str(device))
    print(f"Saved shared-test result: {output}")
    print("Overall:", {k: round(overall[k], 6) if overall[k] is not None else None
                       for k in ("accuracy", "macro_f1", "auc")})
    return output


def main(argv=None):
    args = parse_args(argv)
    if args.check_heads:
        check_all_heads()
        return

    # Verify checkpoint and manifest BEFORE loading a large Hugging Face encoder.
    path, head, feature_dim = read_head(args.model, args.dataset)
    from src.common.shared_test import default_manifest, load_shared_test
    manifest = args.manifest.expanduser() if args.manifest else default_manifest()
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing shared-test manifest: {manifest}")

    set_seed(42)
    device = torch.device(get_device())
    config = {
        "checkpoint": str(path),
        "pretrained_id": MODEL_IDS[args.model],
        "method": "frozen_image_encoder_linear_probe",
        "feature_dim": feature_dim, "batch_size": args.batch_size,
        "seed": 42, "num_images": 9999,
        "score": "softmax(logits)[:,1] = P(FAKE)",
        "preprocessing": "shared canonical images; encoder normalization only; no resize/crop",
        "trained_on": args.dataset, "retrained_for_shared_test": False,
        "metrics_implementation": "local compatible binary metrics; generator fake vs 999 shared reals",
    }

    if args.rescore_only:
        y_true, y_pred, scores, generators = _read_prediction_cache(
            args.model, args.dataset, path, manifest)
        _save_compat(args.model, args.dataset, str(device), config,
                     y_true, y_pred, scores, generators)
        return

    print(f"Model={args.model} | trained_on={args.dataset} | device={device}")
    print(f"Shared manifest: {manifest}")
    encoder, transform = load_encoder(args.model, device)
    # load_shared_test disables the group's canonical preprocessing; processor does
    # only per-model pixel scaling/normalization (resize and center crop disabled).
    ds = load_shared_test(transform=transform, manifest_path=manifest)
    if len(ds) != 9999:
        raise ValueError(f"Expected 9999 images, got {len(ds)}")
    if Counter(int(v) for v in ds.labels) != {0: 999, 1: 9000}:
        raise ValueError("Incorrect shared-test class distribution")
    if len(ds.generators) != len(ds):
        raise ValueError("Generator list length mismatch")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    y_true, y_pred, scores = [], [], []
    with torch.inference_mode():
        for step, (pixels, labels) in enumerate(loader, 1):
            if args.max_batches is not None and step > args.max_batches:
                break
            result = encoder.get_image_features(pixel_values=pixels.to(device))
            x = _tensor_from_features(result).flatten(start_dim=1).float()
            x = nn.functional.normalize(x, dim=-1)
            if x.shape[1] != feature_dim:
                raise ValueError(f"Feature dimension mismatch {x.shape[1]} != {feature_dim}")
            logits = head(x.cpu())
            probabilities = torch.softmax(logits, dim=-1)[:, 1]
            y_true.extend(int(v) for v in labels.tolist())
            y_pred.extend(int(v) for v in logits.argmax(dim=-1).tolist())
            scores.extend(float(v) for v in probabilities.tolist())
            if step % 50 == 0:
                print(f"  Evaluated {len(y_true)}/{len(ds)} images", flush=True)

    if y_true != [int(x) for x in ds.labels[:len(y_true)]]:
        raise ValueError("Prediction order mismatch")
    if not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
        raise ValueError("Invalid probability scores")
    if args.max_batches is not None:
        print(f"SMOKE TEST PASSED: {len(y_true)} images. No official result file was written.")
        return
    if len(y_true) != 9999:
        raise ValueError("Incomplete inference; refusing to save official result")

    # Cache predictions *before* scoring so errors downstream never discard inference.
    _write_prediction_cache(args.model, args.dataset, path, manifest,
                            y_true, y_pred, scores, ds.generators)
    _save_compat(args.model, args.dataset, str(device), config,
                 y_true, y_pred, scores, [str(x) for x in ds.generators])


if __name__ == "__main__":
    main()
