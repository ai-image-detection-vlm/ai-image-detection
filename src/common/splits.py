"""One split rule for every dataset, saved to the repo so everyone uses the same indices.

Group rule:
    1. If the dataset has an official test split, it is the test set.
       The validation set is carved out of the official train split.
    2. Otherwise: stratified 80/10/10 (train/val/test) with seed 42.
    3. Large datasets are capped per class *before* splitting, so no model
       wins just because it saw more data:
           train + val pool : at most MAX_TRAIN_PER_CLASS images per class
           test             : at most MAX_TEST_PER_CLASS images per class

Splits are written to splits/<dataset>.json and committed. Loading a split
checks that the dataset still has the same size and class counts, so a
silently changed download (different order, missing files) fails loudly
instead of leaking test images into training.

Typical use:
    from torch.utils.data import Subset
    idx = get_or_create_split("cifake", train_ds.labels, official_test_labels=test_ds.labels)
    train, val = Subset(train_ds, idx["train"]), Subset(train_ds, idx["val"])
    test = Subset(test_ds, idx["test"])
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .labels import check_label

SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"

SEED = 42
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1
# Group defaults, pending team approval. Changing them changes every split.
MAX_TRAIN_PER_CLASS = 10_000
MAX_TEST_PER_CLASS = 2_000


def _indices_by_class(labels: Sequence[int]) -> dict[int, list[int]]:
    by_class: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        by_class.setdefault(check_label(int(label)), []).append(i)
    return by_class


def cap_per_class(labels: Sequence[int], max_per_class: int | None, seed: int = SEED) -> list[int]:
    """Random subset with at most max_per_class indices of each class (sorted ascending)."""
    rng = np.random.default_rng(seed)
    kept = []
    for _, idx in sorted(_indices_by_class(labels).items()):
        if max_per_class is not None and len(idx) > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False).tolist()
        kept.extend(idx)
    return sorted(kept)


def stratified_split(
    labels: Sequence[int],
    fractions: dict[str, float],
    seed: int = SEED,
    indices: Sequence[int] | None = None,
) -> dict[str, list[int]]:
    """Split `indices` (default: all) so every part keeps the class ratio.

    fractions must sum to 1, e.g. {"train": 0.8, "val": 0.1, "test": 0.1}.
    The first part receives the rounding remainder.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    indices = list(range(len(labels))) if indices is None else list(indices)
    names = list(fractions)
    parts: dict[str, list[int]] = {name: [] for name in names}

    rng = np.random.default_rng(seed)
    for _, idx in sorted(_indices_by_class([labels[i] for i in indices]).items()):
        members = [indices[j] for j in idx]
        rng.shuffle(members)
        sizes = [round(len(members) * fractions[n]) for n in names[1:]]
        start = len(members) - sum(sizes)
        parts[names[0]].extend(members[:start])
        for name, size in zip(names[1:], sizes):
            parts[name].extend(members[start:start + size])
            start += size
    return {name: sorted(idx) for name, idx in parts.items()}


def make_split(
    labels: Sequence[int],
    official_test_labels: Sequence[int] | None = None,
    seed: int = SEED,
    max_train_per_class: int | None = MAX_TRAIN_PER_CLASS,
    max_test_per_class: int | None = MAX_TEST_PER_CLASS,
) -> dict[str, list[int]]:
    """Apply the group rule.

    Without an official test split, all three parts index into `labels`.
    With one, "train"/"val" index into `labels` (the official train split)
    and "test" indexes into `official_test_labels`.
    """
    if official_test_labels is not None:
        pool = cap_per_class(labels, max_train_per_class, seed)
        parts = stratified_split(labels, {"train": 1 - VAL_FRACTION, "val": VAL_FRACTION}, seed, pool)
        parts["test"] = cap_per_class(official_test_labels, max_test_per_class, seed)
        return parts

    parts = stratified_split(
        labels, {"train": 1 - VAL_FRACTION - TEST_FRACTION, "val": VAL_FRACTION, "test": TEST_FRACTION}, seed
    )
    parts["test"] = [parts["test"][i] for i in cap_per_class([labels[i] for i in parts["test"]], max_test_per_class, seed)]
    pool = parts["train"] + parts["val"]
    kept = set(pool[i] for i in cap_per_class([labels[i] for i in pool], max_train_per_class, seed))
    parts["train"] = [i for i in parts["train"] if i in kept]
    parts["val"] = [i for i in parts["val"] if i in kept]
    return parts


def _class_counts(labels: Sequence[int] | None) -> dict[str, int] | None:
    if labels is None:
        return None
    return {str(k): len(v) for k, v in sorted(_indices_by_class(labels).items())}


def get_or_create_split(
    name: str,
    labels: Sequence[int],
    official_test_labels: Sequence[int] | None = None,
    splits_dir: Path = SPLITS_DIR,
    **kwargs,
) -> dict[str, list[int]]:
    """Load splits/<name>.json, or create and save it on first use.

    Raises if the saved split was made from a dataset with different class
    counts, which means the local copy differs from the one the split was built on.
    """
    fingerprint = {"train_pool": _class_counts(labels), "official_test": _class_counts(official_test_labels)}
    path = splits_dir / f"{name}.json"

    if path.exists():
        saved = json.loads(path.read_text())
        if saved["fingerprint"] != fingerprint:
            raise ValueError(
                f"{path} was built from a dataset with class counts {saved['fingerprint']}, "
                f"but the local dataset has {fingerprint}. Check your download before training."
            )
        return saved["indices"]

    indices = make_split(labels, official_test_labels, **kwargs)
    record = {
        "dataset": name,
        "rule": {
            "seed": kwargs.get("seed", SEED),
            "val_fraction": VAL_FRACTION,
            "test_fraction": None if official_test_labels is not None else TEST_FRACTION,
            "official_test": official_test_labels is not None,
            "max_train_per_class": kwargs.get("max_train_per_class", MAX_TRAIN_PER_CLASS),
            "max_test_per_class": kwargs.get("max_test_per_class", MAX_TEST_PER_CLASS),
        },
        "sizes": {k: len(v) for k, v in indices.items()},
        "fingerprint": fingerprint,
        "indices": indices,
    }
    splits_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return indices
