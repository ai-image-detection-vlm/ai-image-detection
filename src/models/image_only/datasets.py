"""Datasets used by the image-only role.

Each loader returns (train_pool, val_pool, official_test): the same training
pool twice (training transform, eval transform) and the official test split,
or official_test=None when the dataset has no official test split.
"""

from pathlib import Path

from src.common.data import FolderDataset, HFImageDataset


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


TINY_GENIMAGE_ID = "TheKernel01/Tiny-GenImage"


def load_tiny_genimage(root, transform_train, transform_eval):
    """Tiny-GenImage from the Hugging Face Hub (about 8.4 GB of parquet, cached under `root`).

    Labels are already 0 = real, 1 = fake. The dataset has train (28k) and
    validation (7k) splits and no test split, so its validation split is our
    official test and our validation comes from train (splits.py rule).
    `groups` holds the generator id of each sample.
    """
    from datasets import load_dataset  # imported here so CIFAKE runs without the package

    data = load_dataset(TINY_GENIMAGE_ID, cache_dir=str(Path(root).expanduser()))
    train = data["train"]
    return (
        HFImageDataset(train, group_column="generator", transform=transform_train),
        HFImageDataset(train, group_column="generator", transform=transform_eval),
        HFImageDataset(data["validation"], group_column="generator", transform=transform_eval),
    )


LOADERS = {"cifake": load_cifake, "tiny_genimage": load_tiny_genimage}
