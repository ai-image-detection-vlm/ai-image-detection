"""Label convention shared by every dataset and model in the project.

FAKE is the positive class: precision, recall and F1 are reported for
detecting AI-generated images.
"""

REAL = 0
FAKE = 1

LABEL_NAMES = {REAL: "real", FAKE: "fake"}
VALID_LABELS = frozenset(LABEL_NAMES)


def check_label(label: int) -> int:
    """Return the label unchanged, or raise if it is not REAL or FAKE."""
    if label not in VALID_LABELS:
        raise ValueError(f"label must be {REAL} (real) or {FAKE} (fake), got {label!r}")
    return label
