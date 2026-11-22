"""Dataset contract shared by all students.

Every dataset returns (image, label):
    image: PIL.Image after the canonical preprocessing (or after `transform`, if given)
    label: REAL (0) or FAKE (1)

A new dataset subclasses DetectionDataset and implements __len__, load_raw(i)
and a `labels` list (all labels in index order, read without opening images,
used by splits.py). Preprocessing, label checking and the optional model
transform are handled here, so no student can forget them.
"""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .labels import FAKE, REAL, check_label
from .preprocessing import DEFAULT_CONFIG, PreprocessConfig, preprocess

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class DetectionDataset(Dataset):
    """Base class: subclasses implement __len__ and load_raw(i) -> (PIL.Image, label).

    apply_preprocess=False is only for images already written to disk with
    preprocess_to_jpeg_bytes (e.g. the shared test set), to avoid a second
    JPEG compression.
    """

    def __init__(
        self,
        transform=None,
        preprocess_config: PreprocessConfig = DEFAULT_CONFIG,
        apply_preprocess: bool = True,
    ):
        self.transform = transform
        self.preprocess_config = preprocess_config
        self.apply_preprocess = apply_preprocess

    labels: list[int]  # set by subclasses; one entry per sample, in index order

    def __len__(self) -> int:
        raise NotImplementedError

    def load_raw(self, index: int) -> tuple[Image.Image, int]:
        raise NotImplementedError

    def __getitem__(self, index: int):
        img, label = self.load_raw(index)
        check_label(label)
        if self.apply_preprocess:
            img = preprocess(img, self.preprocess_config)
        else:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


class FolderDataset(DetectionDataset):
    """Images stored as <root>/<real_dir>/... and <root>/<fake_dir>/...

    Fits datasets downloaded as class folders (e.g. CIFAKE uses REAL/ and FAKE/).
    """

    def __init__(self, root, real_dir: str = "REAL", fake_dir: str = "FAKE", **kwargs):
        super().__init__(**kwargs)
        root = Path(root)
        self.samples = [(p, REAL) for p in _list_images(root / real_dir)]
        self.samples += [(p, FAKE) for p in _list_images(root / fake_dir)]
        if not self.samples:
            raise FileNotFoundError(f"no images found under {root / real_dir} or {root / fake_dir}")
        self.labels = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def load_raw(self, index: int):
        path, label = self.samples[index]
        return Image.open(path), label


class ManifestDataset(DetectionDataset):
    """Images listed in a CSV manifest with columns path,label,generator.

    Paths are relative to the manifest's folder. `generators` keeps the
    generator of each sample for per-generator evaluation
    (metrics.evaluate_by_group).
    """

    def __init__(self, manifest_path, **kwargs):
        super().__init__(**kwargs)
        manifest_path = Path(manifest_path)
        base = manifest_path.parent
        with manifest_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.paths = [base / r["path"] for r in rows]
        self.labels = [check_label(int(r["label"])) for r in rows]
        self.generators = [r["generator"] for r in rows]

    def __len__(self) -> int:
        return len(self.paths)

    def load_raw(self, index: int):
        return Image.open(self.paths[index]), self.labels[index]


class HFImageDataset(DetectionDataset):
    """A Hugging Face `datasets.Dataset` with an image column and a 0/1 label column.

    `label_map` translates the dataset's own label values to REAL/FAKE when
    they differ (e.g. {"fake": FAKE, "real": REAL}); by default the values are
    used as they are and must already be 0 = real, 1 = fake. `groups` keeps an
    optional per-sample column (such as the generator) for evaluate_by_group.

    Reading `labels` touches only the label column, so splits.py never decodes
    an image.
    """

    def __init__(self, hf_dataset, image_column="image", label_column="label",
                 label_map=None, group_column=None, **kwargs):
        super().__init__(**kwargs)
        self.data = hf_dataset
        self.image_column = image_column
        raw = hf_dataset[label_column]
        self.labels = [check_label(label_map[v] if label_map else int(v)) for v in raw]
        self.groups = self._read_groups(hf_dataset, group_column) if group_column else None

    @staticmethod
    def _read_groups(hf_dataset, column) -> list:
        """Group values as names. A ClassLabel column (stored as ints) is turned
        into its names, and its real class into "real", which evaluate_by_group
        expects for the images shared by every group."""
        values = list(hf_dataset[column])
        feature = getattr(hf_dataset, "features", {}).get(column)
        if not hasattr(feature, "int2str"):
            return values
        names = [n if n.lower() != "real" else "real" for n in feature.names]
        return [names[v] for v in values]

    def __len__(self) -> int:
        return len(self.labels)

    def load_raw(self, index: int):
        return self.data[index][self.image_column], self.labels[index]
