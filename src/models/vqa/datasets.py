"""Datasets used by the VQA role.

Each loader returns (train_pool, val_pool, official_test), the same shape as
the image-only loaders: the training pool twice (training transform, eval
transform) and the official test split. splits.py then picks the indices.
"""

from pathlib import Path

from src.common.data import HFImageDataset, ManifestDataset

DEFACTIFY_ID = "Rajarshi-Roy-research/Defactify_Image_Dataset"

# Only the train and test parquet files are downloaded (about 3.2 GB + 3.7 GB).
# The official validation split is not used: the group rule takes validation
# from 10% of the official train split, the same as for every other dataset.
DEFACTIFY_FILES = {"train": "data/train-*.parquet", "test": "data/test-*.parquet"}

# Label_B of Defactify: which generator made the image (0 = real COCO photo).
# "real" must stay "real": metrics.evaluate_by_group pairs that group with every generator.
DEFACTIFY_GENERATORS = {0: "real", 1: "sd21", 2: "sdxl", 3: "sd3", 4: "dalle3", 5: "midjourney"}


def _defactify_view(split, transform):
    # Label_A is already 0 = real, 1 = AI-generated, so it matches src.common.labels as it is.
    ds = HFImageDataset(split, image_column="Image", label_column="Label_A",
                        group_column="Label_B", transform=transform)
    ds.groups = [DEFACTIFY_GENERATORS[g] for g in ds.groups]
    return ds


def load_defactify(root, transform_train, transform_eval):
    """Defactify MS COCOAI from the Hugging Face Hub, cached under `root`.

    Every caption has 1 real COCO photo and 5 generated images (SD 2.1, SDXL,
    SD 3, DALL-E 3, Midjourney v6), so the raw data is 1 real : 5 fake.
    splits.py caps each class (train + val <= 10k, test <= 2k), which gives a
    7k real : 10k fake training pool and a balanced 2k : 2k test set.
    """
    from datasets import load_dataset  # imported here so other datasets run without the package

    data = load_dataset(DEFACTIFY_ID, data_files=DEFACTIFY_FILES, cache_dir=str(Path(root).expanduser()))
    return (
        _defactify_view(data["train"], transform_train),
        _defactify_view(data["train"], transform_eval),
        _defactify_view(data["test"], transform_eval),
    )


def _artifact_view(manifest, transform):
    ds = ManifestDataset(manifest, transform=transform)
    ds.groups = ds.generators  # train.py reads `groups` for the per-generator test metrics
    return ds


def load_artifact(root, transform_train, transform_eval):
    """Balanced ArtiFact subset made by prepare_artifact_subset.py and unzipped to `root`.

    20,000 real images (10 sources, about 2,000 each) and 20,000 fake images
    (25 generators, 800 each), all 200x200 JPEG. ArtiFact has no official test
    split, so splits.py cuts 80/10/10 and caps it: 2,000 test and 10,000
    train + val images per class.
    """
    manifest = Path(root).expanduser() / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found; unzip artifact_subset.zip from Kaggle into {root}")
    return _artifact_view(manifest, transform_train), _artifact_view(manifest, transform_eval), None


LOADERS = {"defactify": load_defactify, "artifact": load_artifact}
