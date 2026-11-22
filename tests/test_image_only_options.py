import unittest

from src.common.labels import FAKE, REAL
import numpy as np
from PIL import Image

from src.models.image_only.eval_shared_test import JpegRecompress
from src.models.image_only.models import build_model, freeze_backbone
from src.models.image_only.train import exclude_generator, run_label


class FakePool:
    """Stand-in for a dataset: only labels and groups are read."""

    def __init__(self, labels, groups):
        self.labels, self.groups = labels, groups


class ImageOnlyOptionTests(unittest.TestCase):
    def test_run_label(self):
        self.assertEqual(run_label("resnet50", None), "resnet50")
        self.assertEqual(run_label("vit_b_16", "probe"), "vit_b_16-probe")

    def test_exclude_generator_keeps_balance_and_test(self):
        # 6 reals, 3 ADM fakes, 3 GLIDE fakes
        labels = [REAL] * 6 + [FAKE] * 6
        groups = ["real"] * 6 + ["ADM"] * 3 + ["GLIDE"] * 3
        pool = FakePool(labels, groups)
        idx = {"train": list(range(12)), "val": [], "test": [0, 6, 9]}
        out = exclude_generator(idx, pool, "GLIDE", "tiny_genimage")
        kept = out["train"]
        self.assertFalse(any(groups[i] == "GLIDE" for i in kept))
        self.assertEqual(sum(labels[i] == REAL for i in kept), sum(labels[i] == FAKE for i in kept))
        self.assertEqual(out["test"], idx["test"])

    def test_exclude_generator_rejects_unknown(self):
        pool = FakePool([REAL, FAKE], ["real", "ADM"])
        with self.assertRaises(SystemExit):
            exclude_generator({"train": [0, 1], "val": [], "test": []}, pool, "real", "x")
        with self.assertRaises(SystemExit):
            exclude_generator({"train": [0, 1], "val": [], "test": []}, FakePool([REAL], None), "ADM", "cifake")

    def test_freeze_backbone_leaves_only_the_head(self):
        for name in ("resnet50", "vit_b_16"):
            model = build_model(name, pretrained=False)
            trainable = freeze_backbone(model, name)
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.assertEqual(n_trainable, sum(p.numel() for p in trainable))
            self.assertEqual(n_trainable, 768 * 2 + 2 if name == "vit_b_16" else 2048 * 2 + 2)


class JpegRecompressTests(unittest.TestCase):
    def test_lower_quality_changes_pixels_more(self):
        rng = np.random.default_rng(0)
        img = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
        src = np.asarray(img, dtype=float)
        err = {q: np.abs(np.asarray(JpegRecompress(q)(img), dtype=float) - src).mean() for q in (95, 50, 10)}
        self.assertLess(err[95], err[50])
        self.assertLess(err[50], err[10])
        self.assertEqual(JpegRecompress(50)(img).size, (64, 64))

    def test_rejects_bad_quality(self):
        with self.assertRaises(ValueError):
            JpegRecompress(0)


class GradCamTests(unittest.TestCase):
    def test_maps_have_image_size_and_unit_range(self):
        import torch
        from src.models.image_only.gradcam import grad_cam
        torch.manual_seed(0)
        for name in ("resnet50", "vit_b_16"):
            model = build_model(name, pretrained=False).eval()
            cams, probs = grad_cam(model, name, torch.randn(2, 3, 224, 224))
            self.assertEqual(cams.shape, (2, 224, 224))
            self.assertGreaterEqual(cams.min(), 0.0)
            self.assertLessEqual(cams.max(), 1.0 + 1e-6)
            self.assertEqual(probs.shape, (2,))

    def test_pick_indices_puts_real_first(self):
        from src.models.image_only.gradcam import pick_indices
        groups = pick_indices(["sdxl", "real", "glide", "real", "sdxl"], per_group=1)
        self.assertEqual([g for g, _ in groups], ["real", "glide", "sdxl"])
        self.assertTrue(all(len(ix) == 1 for _, ix in groups))


if __name__ == "__main__":
    unittest.main()
