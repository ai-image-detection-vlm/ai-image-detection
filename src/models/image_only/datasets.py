"""Datasets used by the image-only role.

Each loader returns (train_pool, official_test): two DetectionDatasets, or
official_test=None when the dataset has no official test split.
"""

from pathlib import Path

from src.common.data import FolderDataset


def load_cifake(root, transform_train, transform_eval):
    """CIFAKE from Kaggle, unzipped as <root>/train/{REAL,FAKE} and <root>/test/{REAL,FAKE}.

    Returns three views: train pool with training transform, the same pool with
    the eval transform (for validation), and the official test split.
    """
    root = Path(root).expanduser()
    return (
        FolderDataset(root / "train", transform=transform_train),
        FolderDataset(root / "train", transform=transform_eval),
        FolderDataset(root / "test", transform=transform_eval),
    )


LOADERS = {"cifake": load_cifake}
