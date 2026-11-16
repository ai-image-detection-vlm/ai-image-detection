import tempfile
import unittest
from pathlib import Path

from src.common.labels import FAKE, REAL
from src.common.splits import cap_per_class, get_or_create_split, make_split, stratified_split


def _labels(n_real: int, n_fake: int) -> list[int]:
    # Interleaved so a split that ignores labels would not keep the ratio by accident.
    out = [REAL] * n_real + [FAKE] * n_fake
    return out[::2] + out[1::2]


class SplitTests(unittest.TestCase):
    def test_parts_are_disjoint_and_cover_everything(self):
        labels = _labels(500, 300)
        parts = make_split(labels, max_train_per_class=None, max_test_per_class=None)
        all_idx = parts["train"] + parts["val"] + parts["test"]
        self.assertEqual(len(all_idx), len(set(all_idx)))
        self.assertEqual(sorted(all_idx), list(range(len(labels))))

    def test_80_10_10_and_class_ratio_kept(self):
        labels = _labels(500, 300)
        parts = make_split(labels, max_train_per_class=None, max_test_per_class=None)
        self.assertEqual({k: len(v) for k, v in parts.items()}, {"train": 640, "val": 80, "test": 80})
        for name, idx in parts.items():
            fake_ratio = sum(labels[i] == FAKE for i in idx) / len(idx)
            self.assertAlmostEqual(fake_ratio, 300 / 800, delta=0.01, msg=name)

    def test_deterministic_and_seed_dependent(self):
        labels = _labels(200, 200)
        self.assertEqual(make_split(labels), make_split(labels))
        self.assertNotEqual(make_split(labels, seed=1)["test"], make_split(labels, seed=2)["test"])

    def test_caps_limit_each_class(self):
        labels = _labels(5000, 1000)
        parts = make_split(labels, max_train_per_class=600, max_test_per_class=50)
        pool = parts["train"] + parts["val"]
        self.assertEqual(sum(labels[i] == REAL for i in pool), 600)
        self.assertEqual(sum(labels[i] == FAKE for i in pool), 600)
        self.assertEqual(sum(labels[i] == REAL for i in parts["test"]), 50)
        self.assertEqual(sum(labels[i] == FAKE for i in parts["test"]), 50)
        self.assertFalse(set(pool) & set(parts["test"]))

    def test_official_test_split_is_used_as_test(self):
        train_labels, test_labels = _labels(900, 900), _labels(100, 100)
        parts = make_split(train_labels, official_test_labels=test_labels, max_test_per_class=None)
        self.assertEqual(sorted(parts["test"]), list(range(200)))
        self.assertEqual(len(parts["val"]), 180)
        self.assertEqual(len(parts["train"]), 1620)

    def test_cap_and_stratified_helpers(self):
        self.assertEqual(len(cap_per_class(_labels(10, 3), 5)), 8)
        with self.assertRaises(ValueError):
            stratified_split([REAL, FAKE], {"train": 0.5, "val": 0.4})

    def test_saved_split_is_reused_and_guards_against_changed_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = _labels(100, 100)
            first = get_or_create_split("toy", labels, splits_dir=Path(tmp))
            self.assertTrue((Path(tmp) / "toy.json").exists())
            self.assertEqual(get_or_create_split("toy", labels, splits_dir=Path(tmp)), first)
            with self.assertRaises(ValueError):
                get_or_create_split("toy", _labels(99, 100), splits_dir=Path(tmp))


if __name__ == "__main__":
    unittest.main()
