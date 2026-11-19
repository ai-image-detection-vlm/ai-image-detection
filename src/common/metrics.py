"""Evaluation metrics, identical for every student.

Written without scikit-learn so the definition is explicit and has no
extra dependency. FAKE is the positive class.
"""

from collections.abc import Sequence

from .labels import FAKE, check_label


def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, int]:
    """Count true/false positives/negatives, with FAKE as the positive class."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} labels vs {len(y_pred)} predictions")
    if len(y_true) == 0:
        raise ValueError("cannot evaluate an empty prediction list")

    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for t, p in zip(y_true, y_pred):
        t, p = check_label(t), check_label(p)
        if t == FAKE:
            counts["tp" if p == FAKE else "fn"] += 1
        else:
            counts["fp" if p == FAKE else "tn"] += 1
    return counts


def _safe_div(num: float, den: float) -> float:
    # Same convention as scikit-learn's zero_division=0.
    return num / den if den else 0.0


def _f1(tp: int, fp: int, fn: int) -> float:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return _safe_div(2 * precision * recall, precision + recall)


def metrics_from_counts(c: dict[str, int]) -> dict[str, float]:
    """All metrics from confusion counts; also recomputes metrics of saved results.

    f1 scores the FAKE class only. macro_f1 is the mean of the FAKE-class and
    REAL-class F1, so both classes weigh the same even when the data is
    imbalanced: a model that calls everything fake keeps a high f1 on fake-heavy
    data, but its REAL-class F1 is 0, which pulls macro_f1 down.
    """
    n = c["tp"] + c["fp"] + c["tn"] + c["fn"]
    if n == 0:
        raise ValueError("cannot evaluate an empty prediction list")
    f1_fake = _f1(c["tp"], c["fp"], c["fn"])
    f1_real = _f1(c["tn"], c["fn"], c["fp"])  # REAL as positive: roles of the counts swap
    return {
        "accuracy": (c["tp"] + c["tn"]) / n,
        "precision": _safe_div(c["tp"], c["tp"] + c["fp"]),
        "recall": _safe_div(c["tp"], c["tp"] + c["fn"]),
        "f1": f1_fake,
        "macro_f1": (f1_fake + f1_real) / 2,
        "n": n,
        **{k: c[k] for k in ("tp", "fp", "tn", "fn")},
    }


def evaluate(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    """Accuracy, precision, recall, F1 (positive class = FAKE) and macro-F1."""
    return metrics_from_counts(confusion_counts(y_true, y_pred))


def evaluate_by_group(
    y_true: Sequence[int], y_pred: Sequence[int], groups: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Evaluate separately for each group (e.g. each generator of the shared test set).

    Samples whose group is "real" are added to every other group, so each
    generator is scored on its own fakes against the same real images.
    """
    if not (len(y_true) == len(y_pred) == len(groups)):
        raise ValueError("y_true, y_pred and groups must have the same length")

    real_idx = [i for i, g in enumerate(groups) if g == "real"]
    results = {}
    for name in sorted(set(groups) - {"real"}):
        idx = real_idx + [i for i, g in enumerate(groups) if g == name]
        results[name] = evaluate([y_true[i] for i in idx], [y_pred[i] for i in idx])
    return results
