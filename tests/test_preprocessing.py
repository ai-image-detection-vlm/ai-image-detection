import io
import unittest

import numpy as np
from PIL import Image

from src.common.preprocessing import PreprocessConfig, preprocess, preprocess_to_jpeg_bytes


def _gradient(w: int, h: int, mode: str = "RGB") -> Image.Image:
    """Deterministic test image with real structure (a flat color would hide resize bugs)."""
    x = np.linspace(0, 255, w, dtype=np.float32)
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    arr = np.stack([np.broadcast_to(x, (h, w)), np.broadcast_to(y, (h, w)), (x + y) / 2 * np.ones((h, w))], axis=-1)
    return Image.fromarray(arr.astype(np.uint8)).convert(mode)


def _roundtrip(img: Image.Image, fmt: str, **save_kwargs) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return Image.open(io.BytesIO(buf.getvalue()))


class PreprocessTests(unittest.TestCase):
    def test_output_is_canonical_for_any_input(self):
        cases = {
            "tiny 32x32 (CIFAKE)": _gradient(32, 32),
            "wide photo": _gradient(1200, 800),
            "tall photo": _gradient(600, 1000),
            "RGBA png": _gradient(512, 512, "RGBA"),
            "grayscale": _gradient(300, 300, "L"),
            "palette": _gradient(300, 300).convert("P"),
        }
        for name, img in cases.items():
            with self.subTest(name):
                out = preprocess(img)
                self.assertEqual(out.size, (224, 224))
                self.assertEqual(out.mode, "RGB")

    def test_custom_size(self):
        self.assertEqual(preprocess(_gradient(500, 400), PreprocessConfig(size=256)).size, (256, 256))

    def test_deterministic(self):
        img = _gradient(640, 480)
        self.assertEqual(preprocess_to_jpeg_bytes(img), preprocess_to_jpeg_bytes(img))

    def test_saved_bytes_match_in_memory_result(self):
        # Images written to disk by the shared-test script must equal what preprocess() returns.
        img = _gradient(640, 480)
        from_disk = np.asarray(Image.open(io.BytesIO(preprocess_to_jpeg_bytes(img))))
        np.testing.assert_array_equal(from_disk, np.asarray(preprocess(img)))

    def test_file_format_shortcut_is_removed(self):
        # Same picture stored as PNG (typical fake) and as high-quality JPEG (typical real photo)
        # must come out nearly identical, so a model cannot tell them apart by format.
        img = _gradient(800, 600)
        a = np.asarray(preprocess(_roundtrip(img, "PNG")), dtype=np.float32)
        b = np.asarray(preprocess(_roundtrip(img, "JPEG", quality=98)), dtype=np.float32)
        self.assertLess(np.abs(a - b).mean(), 1.0)

    def test_resolution_shortcut_is_removed(self):
        # The same scene at two resolutions maps to nearly the same canonical image.
        a = np.asarray(preprocess(_gradient(2000, 1500)), dtype=np.float32)
        b = np.asarray(preprocess(_gradient(400, 300)), dtype=np.float32)
        self.assertLess(np.abs(a - b).mean(), 2.0)

    def test_exif_orientation_is_applied(self):
        img = _gradient(400, 200)
        exif = Image.Exif()
        exif[0x0112] = 6  # Orientation: rotate 90 degrees
        rotated_file = _roundtrip(img, "JPEG", quality=98, exif=exif.tobytes())
        upright = np.asarray(preprocess(img.transpose(Image.Transpose.ROTATE_270)), dtype=np.float32)
        self.assertLess(np.abs(np.asarray(preprocess(rotated_file), dtype=np.float32) - upright).mean(), 2.0)


if __name__ == "__main__":
    unittest.main()
