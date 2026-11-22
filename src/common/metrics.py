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


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve, with FAKE as the positive class.

    AUC is the probability that a random FAKE image gets a higher score than a
    random REAL image (ties count half). It needs no threshold, so it tells a
    model that ranks the two classes well but sits at the wrong threshold apart
    from one that cannot separate them at all (AUC 0.5).

    Computed with the rank-sum (Mann-Whitney U) formula: sort all scores, give
    tied scores their average rank, then
        AUC = (sum of FAKE ranks - n_fake * (n_fake + 1) / 2) / (n_fake * n_real)
    """
    if len(y_true) != len(scores):
        raise ValueError(f"length mismatch: {len(y_true)} labels vs {len(scores)} scores")
    labels = [check_label(t) for t in y_true]
    n_fake = sum(1 for t in labels if t == FAKE)
    n_real = len(labels) - n_fake
    if n_fake == 0 or n_real == 0:
        raise ValueError("AUC needs at least one FAKE and one REAL sample")

    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    fake_rank_sum = sum(r for r, t in zip(ranks, labels) if t == FAKE)
    return (fake_rank_sum - n_fake * (n_fake + 1) / 2) / (n_fake * n_real)


def evaluate(
    y_true: Sequence[int], y_pred: Sequence[int], scores: Sequence[float] | None = None
) -> dict[str, float]:
    """Accuracy, precision, recall, F1 (positive class = FAKE) and macro-F1.

    If scores (the model's FAKE probability per sample) are given, "auc" is added;
    it is None when only one class is present (e.g. a tiny smoke-test batch).
    """
    metrics = metrics_from_counts(confusion_counts(y_true, y_pred))
    if scores is not None:
        both = len({check_label(t) for t in y_true}) == 2
        metrics["auc"] = roc_auc(y_true, scores) if both else None
    return metrics


def evaluate_by_group(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    groups: Sequence[str],
    scores: Sequence[float] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate separately for each group (e.g. each generator of the shared test set).

    Samples whose group is "real" are added to every other group, so each
    generator is scored on its own fakes against the same real images.
    """
    if not (len(y_true) == len(y_pred) == len(groups)):
        raise ValueError("y_true, y_pred and groups must have the same length")
    if scores is not None and len(scores) != len(y_true):
        raise ValueError("scores must have the same length as y_true")

    real_idx = [i for i, g in enumerate(groups) if g == "real"]
    results = {}
    for name in sorted(set(groups) - {"real"}):
        idx = real_idx + [i for i, g in enumerate(groups) if g == name]
        group_scores = [scores[i] for i in idx] if scores is not None else None
        results[name] = evaluate([y_true[i] for i in idx], [y_pred[i] for i in idx], group_scores)
    return results
