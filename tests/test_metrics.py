import unittest

from src.common.labels import FAKE, REAL
from src.common.metrics import evaluate, evaluate_by_group


class MetricsTests(unittest.TestCase):
    def test_hand_computed_example(self):
        # 4 fake (3 caught), 4 real (1 false alarm) -> tp=3 fn=1 fp=1 tn=3
        y_true = [FAKE, FAKE, FAKE, FAKE, REAL, REAL, REAL, REAL]
        y_pred = [FAKE, FAKE, FAKE, REAL, FAKE, REAL, REAL, REAL]
        m = evaluate(y_true, y_pred)
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (3, 1, 1, 3))
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["precision"], 0.75)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["f1"], 0.75)

    def test_always_real_model_gets_zero_f1(self):
        # A model that never predicts fake can still have 50% accuracy; F1 exposes it.
        m = evaluate([FAKE, REAL, FAKE, REAL], [REAL] * 4)
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertEqual(m["f1"], 0.0)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            evaluate([FAKE, REAL], [FAKE])
        with self.assertRaises(ValueError):
            evaluate([], [])
        with self.assertRaises(ValueError):
            evaluate([2], [FAKE])

    def test_per_generator_scores_share_the_real_images(self):
        y_true = [REAL, REAL, FAKE, FAKE, FAKE, FAKE]
        y_pred = [REAL, REAL, FAKE, FAKE, REAL, REAL]
        groups = ["real", "real", "sdxl", "sdxl", "dalle3", "dalle3"]
        by_gen = evaluate_by_group(y_true, y_pred, groups)
        self.assertEqual(set(by_gen), {"sdxl", "dalle3"})
        self.assertEqual(by_gen["sdxl"]["n"], 4)  # 2 real + 2 sdxl
        self.assertAlmostEqual(by_gen["sdxl"]["accuracy"], 1.0)
        self.assertAlmostEqual(by_gen["dalle3"]["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
