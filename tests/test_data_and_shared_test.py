import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_shared_test import main as prepare_shared_test
from src.common.data import FolderDataset, HFImageDataset, ManifestDataset
from src.common.labels import FAKE, REAL
from src.common.metrics import evaluate_by_group
from src.common.preprocessing import preprocess


def _save_noise(path: Path, size=(300, 200), seed=0, fmt=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format=fmt)


class FolderDatasetTests(unittest.TestCase):
    def test_labels_and_canonical_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _save_noise(root / "REAL" / "a.jpg", seed=1)
            _save_noise(root / "FAKE" / "b.png", seed=2)
            ds = FolderDataset(root)
            self.assertEqual(len(ds), 2)
            labels = sorted(ds[i][1] for i in range(len(ds)))
            self.assertEqual(labels, [REAL, FAKE])
            self.assertEqual(ds[0][0].size, (224, 224))

    def test_transform_is_applied_after_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _save_noise(root / "REAL" / "a.jpg")
            ds = FolderDataset(root, transform=lambda img: img.size)
            self.assertEqual(ds[0][0], (224, 224))

    def test_empty_folder_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                FolderDataset(tmp)


class SharedTestSetTests(unittest.TestCase):
    def test_end_to_end_with_local_real_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for gen in ("dalle3", "sdxl"):
                for i in range(2):
                    _save_noise(tmp / "synthbuster" / gen / f"img{i}.png", seed=hash((gen, i)) % 1000)
            (tmp / "synthbuster" / "prompts.csv").write_text("not an image\n")
            for i in range(2):
                _save_noise(tmp / "raise" / f"r{i}.tif", size=(800, 600), seed=100 + i, fmt="TIFF")

            out = tmp / "shared_test"
            prepare_shared_test(
                ["--synthbuster-dir", str(tmp / "synthbuster"), "--raise-dir", str(tmp / "raise"), "--out-dir", str(out)]
            )

            with (out / "manifest.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(r["label"] == str(REAL) for r in rows), 2)

            ds = ManifestDataset(out / "manifest.csv", apply_preprocess=False)
            self.assertEqual(len(ds), 6)
            self.assertEqual(ds[0][0].size, (224, 224))
            self.assertEqual(sorted(set(ds.generators)), ["dalle3", "real", "sdxl"])

            # Files on disk are already canonical: loading them must equal preprocessing the source.
            src = Image.open(tmp / "synthbuster" / "dalle3" / "img0.png")
            idx = next(i for i, p in enumerate(ds.paths) if p.name == "img0.jpg" and "dalle3" in p.parts)
            np.testing.assert_array_equal(np.asarray(ds[idx][0]), np.asarray(preprocess(src)))

            # The manifest plugs straight into per-generator evaluation.
            by_gen = evaluate_by_group(ds.labels, ds.labels, ds.generators)
            self.assertEqual(by_gen["sdxl"]["accuracy"], 1.0)
            self.assertEqual(by_gen["sdxl"]["n"], 4)


if __name__ == "__main__":
    unittest.main()


class HFImageDatasetTests(unittest.TestCase):
    def _hf(self, labels):
        from datasets import Dataset
        imgs = [Image.fromarray(np.full((40, 60, 3), 10 * i, dtype=np.uint8)) for i in range(len(labels))]
        return Dataset.from_dict({"image": imgs, "label": labels, "generator": ["g"] * len(labels)})

    def test_labels_groups_and_canonical_images(self):
        ds = HFImageDataset(self._hf([REAL, FAKE, FAKE]), group_column="generator")
        self.assertEqual(ds.labels, [REAL, FAKE, FAKE])
        self.assertEqual(ds.groups, ["g", "g", "g"])
        img, label = ds[1]
        self.assertEqual((img.size, label), ((224, 224), FAKE))

    def test_label_map_and_invalid_labels(self):
        ds = HFImageDataset(self._hf(["real", "fake"]), label_map={"real": REAL, "fake": FAKE})
        self.assertEqual(ds.labels, [REAL, FAKE])
        with self.assertRaises(ValueError):
            HFImageDataset(self._hf([0, 2]))


class HFClassLabelGroupTests(unittest.TestCase):
    def test_classlabel_groups_become_names_and_real_is_lowercase(self):
        from datasets import ClassLabel, Dataset, Features, Image as HFImage, Value
        imgs = [Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)) for _ in range(3)]
        features = Features({"image": HFImage(), "label": Value("int64"),
                             "generator": ClassLabel(names=["Real", "ADM", "GLIDE"])})
        hf = Dataset.from_dict({"image": imgs, "label": [REAL, FAKE, FAKE], "generator": [0, 1, 2]},
                               features=features)
        ds = HFImageDataset(hf, group_column="generator")
        self.assertEqual(ds.groups, ["real", "ADM", "GLIDE"])
