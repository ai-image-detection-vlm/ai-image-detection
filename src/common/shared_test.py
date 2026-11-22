"""The shared test set (Synthbuster fakes + RAISE-1k reals), the same for every model.

Every student evaluates every trained model here, so the group can compare
models that were trained on different datasets. Nothing is trained or tuned
on this set.

How to use it, whatever the model:

    ds = load_shared_test(transform=my_eval_transform)
    y_pred = ...  # your model's 0/1 predictions, in the order of ds
    scores = ...  # optional: P(FAKE) per image, same order; adds "auc"
    save_shared_test_run("guney", "resnet50", "cifake", ds.labels, y_pred,
                         ds.generators, config, device, scores=scores)

The set is built by scripts/prepare_shared_test.py. Images are already in
canonical form, so they are loaded with apply_preprocess=False.
"""

import os
from collections.abc import Sequence
from pathlib import Path

from .data import ManifestDataset
from .metrics import evaluate, evaluate_by_group
from .results import RESULTS_DIR, save_run

SPLIT_NAME = "shared_test"


def default_manifest() -> Path:
    """$SHARED_TEST_DIR/manifest.csv, or ~/data/shared_test/manifest.csv."""
    root = os.environ.get("SHARED_TEST_DIR", "~/data/shared_test")
    return Path(root).expanduser() / "manifest.csv"


def load_shared_test(transform=None, manifest_path=None) -> ManifestDataset:
    path = Path(manifest_path) if manifest_path else default_manifest()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Unzip shared_test.zip there or set SHARED_TEST_DIR."
        )
    return ManifestDataset(path, transform=transform, apply_preprocess=False)


def score_shared_test(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    generators: Sequence[str],
    scores: Sequence[float] | None = None,
) -> dict:
    """Overall metrics plus one entry per generator.

    Overall is 9000 fake : 999 real, so read macro_f1 there, not f1. Each
    per-generator entry is balanced (its 1000 fakes against the same 999 reals).
    With scores (P(FAKE) per image), every entry also gets "auc".
    """
    return {
        **evaluate(y_true, y_pred, scores),
        "by_generator": evaluate_by_group(y_true, y_pred, generators, scores),
    }


def save_shared_test_run(
    student: str,
    model: str,
    train_dataset: str,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    generators: Sequence[str],
    config: dict,
    device: str,
    results_dir: Path = RESULTS_DIR,
    scores: Sequence[float] | None = None,
    split: str = SPLIT_NAME,
) -> Path:
    """Score and save as results/<student>__<model>__<train_dataset>__<split>.json.

    `split` stays "shared_test" except for variants of the same images, such as
    the JPEG robustness runs ("shared_test_jpeg50").
    """
    metrics = score_shared_test(y_true, y_pred, generators, scores)
    return save_run(student, model, train_dataset, split, metrics, config, device,
                    results_dir=results_dir)
