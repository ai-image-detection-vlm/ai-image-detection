"""Fine-tune a VQA detector (BLIP-base or Qwen2-VL-2B) with LoRA and record its results.

Usage (from the repo root):
    python -m src.models.vqa.train --dataset defactify --data-root ~/data/defactify
    python -m src.models.vqa.train --dataset defactify --data-root ~/data/defactify --epochs 0   # zero-shot
    python -m src.models.vqa.train --model qwen2_vl_2b --dataset defactify --data-root ~/data/defactify \
        --batch-size 4 --grad-checkpointing                                                     # Kaggle T4

Procedure (same as the image-only role, so results are comparable):
    1. split the data with the group rule (splits/<dataset>.json)
    2. add LoRA adapters, train them with AdamW + cosine learning-rate decay
    3. after each epoch, score the validation set; keep the adapters with the best validation macro-F1
    4. stop early if validation macro-F1 has not improved for --patience epochs
    5. score the test set once, with the best adapters, and save both results to results/

Model selection uses macro-F1, not FAKE-class F1: Defactify's training pool is
7k real : 10k fake, and FAKE-class F1 can stay high for a model that calls
almost everything fake. The test set is touched only in step 5.

--epochs 0 skips training and scores the pretrained model as it is (zero-shot):
the question is asked without any fine-tuning.

Precision (--dtype auto):
    BLIP-base  -> fp32 (small enough; matches the first BLIP run)
    Qwen2-VL   -> bf16 where the hardware has it (Apple MPS, Ampere+ GPUs),
                  else fp16 with loss scaling (Kaggle T4 has no native bf16)
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.common.labels import FAKE
from src.common.metrics import evaluate, evaluate_by_group
from src.common.results import RESULTS_DIR, save_run
from src.common.runtime import get_device, set_seed
from src.common.splits import SPLITS_DIR, get_or_create_split

from .datasets import LOADERS
from .models import DETECTOR_NAMES, add_lora, build_detector

STUDENT = "kaptan"
REPO_ROOT = Path(__file__).resolve().parents[3]
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def resolve_dtype(choice: str, model_name: str, device: torch.device) -> torch.dtype:
    """--dtype auto: fp32 for BLIP; for Qwen2-VL bf16 if the hardware supports it natively, else fp16.

    including_emulation=False matters on a T4: the default (True) reports bf16 as
    supported because it can be emulated, but emulated bf16 is slow.
    """
    if choice != "auto":
        return DTYPES[choice]
    if model_name == "blip_vqa_base":
        return torch.float32
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float16
    return torch.bfloat16


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int | None = None):
    """Return (labels, predictions, scores) as Python lists.

    scores is P(FAKE) per image: the softmax of the two answer logits, i.e. the
    probability of "no" when only "yes" and "no" are allowed. evaluate() turns
    it into ROC-AUC, which does not depend on the 0.5 threshold behind argmax.
    """
    model.eval()
    y_true, y_pred, scores = [], [], []
    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        logits = model(images.to(device)).float()
        y_pred += logits.argmax(dim=1).cpu().tolist()
        scores += logits.softmax(dim=1)[:, FAKE].cpu().tolist()
        y_true += labels.tolist()
    return y_true, y_pred, scores


def load_lora(model: nn.Module, ckpt: Path, device: torch.device) -> None:
    """Load a LoRA-only checkpoint written by trainable_state().

    strict=False because the file holds only the LoRA weights; a LoRA weight
    that is missing (e.g. a different --lora-r or target list) still raises.
    """
    result = model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
    missing_lora = [k for k in result.missing_keys if "lora_" in k]
    if missing_lora or result.unexpected_keys:
        raise RuntimeError(f"{ckpt} does not match the model: missing {missing_lora[:3]}, "
                           f"unexpected {result.unexpected_keys[:3]}")


def train_one_epoch(model, loader, optimizer, scheduler, device, scaler=None, max_batches=None,
                    log_every: int = 100) -> float:
    """One pass over the training set; prints a progress line every `log_every` steps.

    scaler (fp16 only) multiplies the loss before backward so small fp16
    gradients do not round to zero, then unscales them before the optimizer step.
    """
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total, count, start = 0.0, 0, time.time()
    n_steps = min(len(loader), max_batches or len(loader))
    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        # Cross-entropy over the two answer logits ("yes" = REAL, "no" = FAKE).
        loss = loss_fn(model(images), labels)
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()
        total += loss.item() * len(labels)
        count += len(labels)
        if (i + 1) % log_every == 0:
            sec = (time.time() - start) / (i + 1)
            print(f"  step {i + 1}/{n_steps} | loss {total / count:.4f} | {sec:.2f} s/step | "
                  f"~{(n_steps - i - 1) * sec / 60:.0f} min left in epoch", flush=True)
    return total / max(count, 1)


def trainable_state(model: nn.Module) -> dict:
    """Only the LoRA weights (a few MB); the frozen pretrained weights come from the Hub."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=DETECTOR_NAMES, default="blip_vqa_base")
    p.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--epochs", type=int, default=3, help="0 = zero-shot evaluation, no training")
    p.add_argument("--patience", type=int, default=2)
    # BLIP: 8 fits a 16 GB Mac (about 8 GB on MPS, 1.3 s/step); 16 needs 13.5 GB and swaps (over 100 s/step).
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--dtype", choices=["auto", *DTYPES], default="auto")
    p.add_argument("--grad-checkpointing", action="store_true", help="Qwen2-VL only: less memory, slower")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100, help="progress line every N training steps")
    p.add_argument("--seed", type=int, default=42)
    # Smoke-test switches: limit work per epoch and write to scratch folders.
    p.add_argument("--max-train-batches", type=int)
    p.add_argument("--max-eval-batches", type=int)
    p.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = get_device()
    dtype = resolve_dtype(args.dtype, args.model, device)
    print(f"device: {device} | model: {args.model} | dtype: {dtype}")

    model = build_detector(args.model, dtype=dtype)
    train_pool, val_pool, official_test = LOADERS[args.dataset](
        args.data_root, model.make_transform(train=True), model.make_transform(train=False)
    )
    idx = get_or_create_split(
        args.dataset,
        train_pool.labels,
        official_test_labels=official_test.labels if official_test is not None else None,
        splits_dir=args.splits_dir,
    )
    test_source = official_test if official_test is not None else val_pool
    print({k: len(v) for k, v in idx.items()})

    def loader(ds, indices, shuffle):
        return DataLoader(
            Subset(ds, indices), batch_size=args.batch_size, shuffle=shuffle,
            num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        )

    val_loader = loader(val_pool, idx["val"], shuffle=False)
    test_loader = loader(test_source, idx["test"], shuffle=False)

    zero_shot = args.epochs == 0
    model_name = f"{args.model}_zeroshot" if zero_shot else args.model
    best_epoch, history = 0, []

    if zero_shot:
        model.to(device)
        y_true, y_pred, scores = predict(model, val_loader, device, args.max_eval_batches)
        best_val = evaluate(y_true, y_pred, scores)
    else:
        add_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
        getattr(model, model.backbone_attr).print_trainable_parameters()
        if args.grad_checkpointing:
            model.enable_gradient_checkpointing()
        model.to(device)

        train_loader = loader(train_pool, idx["train"], shuffle=True)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        steps_per_epoch = min(len(train_loader), args.max_train_batches or len(train_loader))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps_per_epoch)
        scaler = torch.amp.GradScaler(device.type) if dtype == torch.float16 else None

        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt = args.checkpoint_dir / f"{STUDENT}__{args.model}__{args.dataset}__lora.pt"
        best_score, best_val = -1.0, None

        for epoch in range(1, args.epochs + 1):
            start = time.time()
            loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, scaler,
                                   args.max_train_batches, args.log_every)
            y_true, y_pred, scores = predict(model, val_loader, device, args.max_eval_batches)
            val = evaluate(y_true, y_pred, scores)
            history.append({"epoch": epoch, "train_loss": round(loss, 4), "val_macro_f1": round(val["macro_f1"], 4),
                            "val_f1": round(val["f1"], 4), "val_accuracy": round(val["accuracy"], 4),
                            "seconds": round(time.time() - start)})
            print(history[-1], flush=True)
            if val["macro_f1"] > best_score:
                best_score, best_epoch, best_val = val["macro_f1"], epoch, val
                torch.save(trainable_state(model), ckpt)
            elif epoch - best_epoch >= args.patience:
                print(f"early stop: no val macro-F1 gain for {args.patience} epochs")
                break

        load_lora(model, ckpt, device)

    y_true, y_pred, scores = predict(model, test_loader, device, args.max_eval_batches)
    test = evaluate(y_true, y_pred, scores)
    groups = getattr(test_source, "groups", None)
    if groups is not None:
        test["by_generator"] = evaluate_by_group(
            y_true, y_pred, [groups[i] for i in idx["test"][:len(y_true)]], scores)
    print(f"best epoch {best_epoch} | val macro-F1 {best_val['macro_f1']:.4f} | "
          f"test acc {test['accuracy']:.4f} F1 {test['f1']:.4f} macro-F1 {test['macro_f1']:.4f} "
          f"AUC {test['auc'] if test['auc'] is None else round(test['auc'], 4)}")

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update({"best_epoch": best_epoch, "history": history, "split_sizes": {k: len(v) for k, v in idx.items()},
                   "resolved_dtype": str(dtype).replace("torch.", ""), "question": model.question,
                   "selection_metric": "val macro_f1"})
    for split, metrics in (("val", best_val), ("test", test)):
        save_run(STUDENT, model_name, args.dataset, split, metrics, config, str(device), results_dir=args.results_dir)


if __name__ == "__main__":
    main()
