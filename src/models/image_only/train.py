"""Fine-tune an image-only detector and record its validation and test results.

Usage (from the repo root):
    python -m src.models.image_only.train --model resnet50 --dataset cifake --data-root ~/data/cifake

Procedure:
    1. split the data with the group rule (splits/<dataset>.json)
    2. train with AdamW + cosine learning-rate decay
    3. after each epoch, score the validation set; keep the weights with the best validation F1
    4. stop early if validation F1 has not improved for --patience epochs
    5. score the test set once, with the best weights, and save both results to results/

The test set is touched only in step 5, so no choice (epoch, weights) is made by looking at it.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.common.labels import FAKE, REAL
from src.common.metrics import evaluate, evaluate_by_group
from src.common.results import RESULTS_DIR, save_run
from src.common.runtime import get_device, set_seed
from src.common.splits import SPLITS_DIR, get_or_create_split

from .datasets import LOADERS
from .models import build_model, build_transforms, freeze_backbone

STUDENT = "guney"
REPO_ROOT = Path(__file__).resolve().parents[3]


def run_label(model: str, tag: str | None) -> str:
    """Name used in checkpoint and result files: resnet50, or resnet50-<tag>."""
    return f"{model}-{tag}" if tag else model


def exclude_generator(idx: dict, pool, generator: str, dataset: str, seed: int = 42) -> dict:
    """Leave-one-generator-out: remove `generator`'s fakes from train and val.

    The same number of random reals is removed from each, so the classes stay
    balanced as in the base run. The test indices are untouched, so the test
    set still contains that generator and its by_generator entry measures how
    the model does on a generator it never saw.
    """
    groups = getattr(pool, "groups", None)
    if groups is None:
        raise SystemExit(f"--exclude-generator needs a dataset with generator ids; {dataset} has none")
    names = sorted(set(groups) - {"real"})
    if generator not in names:
        raise SystemExit(f"unknown generator {generator!r}; choose from {names}")
    rng = np.random.default_rng(seed)
    out = dict(idx)
    for split in ("train", "val"):
        drop = {i for i in idx[split] if groups[i] == generator}
        reals = [i for i in idx[split] if pool.labels[i] == REAL]
        drop |= set(rng.choice(reals, size=len(drop), replace=False).tolist())
        out[split] = [i for i in idx[split] if i not in drop]
    return out


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int | None = None):
    """Return (labels, predictions, FAKE probabilities) as Python lists."""
    model.eval()
    y_true, y_pred, y_score = [], [], []
    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        logits = model(images.to(device))
        y_pred += logits.argmax(dim=1).cpu().tolist()
        y_score += logits.softmax(dim=1)[:, FAKE].cpu().tolist()
        y_true += labels.tolist()
    return y_true, y_pred, y_score


def train_one_epoch(model, loader, optimizer, scheduler, device, max_batches=None) -> float:
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total, count = 0.0, 0
    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        loss = loss_fn(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(labels)
        count += len(labels)
    return total / max(count, 1)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["resnet50", "vit_b_16"], required=True)
    p.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true", help="random init (debugging only)")
    p.add_argument("--freeze-backbone", action="store_true", help="linear probe: train only the head")
    p.add_argument("--exclude-generator", help="tiny_genimage only: drop this generator's fakes "
                   "(and as many random reals) from train and val; test keeps it")
    p.add_argument("--tag", help="suffix for checkpoint and result names, e.g. probe, seed1, no-GLIDE; "
                   "without it a rerun overwrites the base run")
    # Smoke-test switches: limit work per epoch and write to scratch folders.
    p.add_argument("--max-train-batches", type=int)
    p.add_argument("--max-eval-batches", type=int)
    p.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = get_device()
    print(f"device: {device}")

    train_pool, val_pool, official_test = LOADERS[args.dataset](
        args.data_root, build_transforms(train=True), build_transforms(train=False)
    )
    idx = get_or_create_split(
        args.dataset,
        train_pool.labels,
        official_test_labels=official_test.labels if official_test is not None else None,
        splits_dir=args.splits_dir,
    )
    test_source = official_test if official_test is not None else val_pool
    if args.exclude_generator:
        idx = exclude_generator(idx, train_pool, args.exclude_generator, args.dataset)
    print({k: len(v) for k, v in idx.items()})

    def loader(ds, indices, shuffle):
        return DataLoader(
            Subset(ds, indices), batch_size=args.batch_size, shuffle=shuffle,
            num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        )

    train_loader = loader(train_pool, idx["train"], shuffle=True)
    val_loader = loader(val_pool, idx["val"], shuffle=False)
    test_loader = loader(test_source, idx["test"], shuffle=False)

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    params = freeze_backbone(model, args.model) if args.freeze_backbone else model.parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = min(len(train_loader), args.max_train_batches or len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps_per_epoch)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_name = run_label(args.model, args.tag)
    ckpt = args.checkpoint_dir / f"{STUDENT}__{run_name}__{args.dataset}.pt"
    best_f1, best_epoch, best_val, history = -1.0, 0, None, []

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, args.max_train_batches)
        val = evaluate(*predict(model, val_loader, device, args.max_eval_batches))
        history.append({"epoch": epoch, "train_loss": round(loss, 4), "val_f1": round(val["f1"], 4),
                        "val_accuracy": round(val["accuracy"], 4), "seconds": round(time.time() - start)})
        print(history[-1])
        if val["f1"] > best_f1:
            best_f1, best_epoch, best_val = val["f1"], epoch, val
            torch.save(model.state_dict(), ckpt)
        elif epoch - best_epoch >= args.patience:
            print(f"early stop: no val F1 gain for {args.patience} epochs")
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    y_true, y_pred, y_score = predict(model, test_loader, device, args.max_eval_batches)
    test = evaluate(y_true, y_pred, y_score)
    test_groups = getattr(test_source, "groups", None)
    if test_groups is not None:
        groups = [test_groups[i] for i in idx["test"][: len(y_true)]]
        test["by_generator"] = evaluate_by_group(y_true, y_pred, groups, y_score)
    print(f"best epoch {best_epoch} | val F1 {best_val['f1']:.4f} | test acc {test['accuracy']:.4f} F1 {test['f1']:.4f}")

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update({"best_epoch": best_epoch, "history": history, "split_sizes": {k: len(v) for k, v in idx.items()}})
    for split, metrics in (("val", best_val), ("test", test)):
        save_run(STUDENT, run_name, args.dataset, split, metrics, config, str(device), results_dir=args.results_dir)


if __name__ == "__main__":
    main()
