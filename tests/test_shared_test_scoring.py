import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.common.labels import FAKE, REAL
from src.common.shared_test import load_shared_test, save_shared_test_run, score_shared_test


class SharedTestScoringTests(unittest.TestCase):
    # 2 reals, 2 sdxl fakes (both caught), 2 dalle3 fakes (both missed)
    y_true = [REAL, REAL, FAKE, FAKE, FAKE, FAKE]
    y_pred = [REAL, REAL, FAKE, FAKE, REAL, REAL]
    gens = ["real", "real", "sdxl", "sdxl", "dalle3", "dalle3"]

    def test_overall_and_per_generator(self):
        m = score_shared_test(self.y_true, self.y_pred, self.gens)
        self.assertEqual(m["n"], 6)
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertEqual(set(m["by_generator"]), {"sdxl", "dalle3"})
        self.assertAlmostEqual(m["by_generator"]["sdxl"]["accuracy"], 1.0)
        # dalle3: 2 reals right, 2 fakes missed -> accuracy 0.5, fake F1 0
        self.assertAlmostEqual(m["by_generator"]["dalle3"]["accuracy"], 0.5)
        self.assertEqual(m["by_generator"]["dalle3"]["f1"], 0.0)

    def test_saved_file_name_and_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_shared_test_run("guney", "resnet50", "cifake", self.y_true, self.y_pred,
                                        self.gens, {}, "cpu", results_dir=Path(tmp))
            self.assertEqual(path.name, "guney__resnet50__cifake__shared_test.json")
            record = json.loads(path.read_text())
            self.assertEqual(record["split"], "shared_test")
            self.assertIn("by_generator", record["metrics"])

    def test_missing_manifest_names_the_fix(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"SHARED_TEST_DIR": tmp}):
            with self.assertRaisesRegex(FileNotFoundError, "SHARED_TEST_DIR"):
                load_shared_test()


if __name__ == "__main__":
    unittest.main()
