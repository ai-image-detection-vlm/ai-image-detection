import unittest

from src.common.labels import FAKE, REAL
from src.common.metrics import evaluate, evaluate_by_group, metrics_from_counts, roc_auc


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
        self.assertAlmostEqual(m["macro_f1"], 0.75)  # symmetric errors: REAL F1 is also 0.75

    def test_always_real_model_gets_zero_f1(self):
        # A model that never predicts fake can still have 50% accuracy; F1 exposes it.
        m = evaluate([FAKE, REAL, FAKE, REAL], [REAL] * 4)
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertEqual(m["f1"], 0.0)

    def test_macro_f1_exposes_always_fake_model_on_imbalanced_data(self):
        # 1 real : 5 fake, model says fake for everything.
        # FAKE F1 = 2*(5/6)*1/(5/6+1) = 10/11 ~ 0.909 looks good; REAL F1 = 0.
        m = evaluate([REAL] + [FAKE] * 5, [FAKE] * 6)
        self.assertAlmostEqual(m["f1"], 10 / 11)
        self.assertAlmostEqual(m["macro_f1"], 5 / 11)

    def test_metrics_from_saved_counts_match_evaluate(self):
        y_true = [FAKE, FAKE, FAKE, REAL, REAL, REAL, REAL]
        y_pred = [FAKE, REAL, FAKE, FAKE, REAL, REAL, REAL]
        m = evaluate(y_true, y_pred)
        counts = {k: m[k] for k in ("tp", "fp", "tn", "fn")}
        self.assertEqual(metrics_from_counts(counts), m)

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



class RocAucTests(unittest.TestCase):
    def test_perfect_inverted_and_constant(self):
        y = [REAL, REAL, FAKE, FAKE]
        self.assertEqual(roc_auc(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(roc_auc(y, [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(roc_auc(y, [0.5] * 4), 0.5)  # all ties: no ranking at all

    def test_hand_computed_with_tie(self):
        # fake/real pairs: (0.4 vs 0.1) win, (0.4 vs 0.4) tie, (0.9 vs 0.1) win, (0.9 vs 0.4) win
        # -> (3 + 0.5) / 4
        self.assertAlmostEqual(roc_auc([REAL, REAL, FAKE, FAKE], [0.1, 0.4, 0.4, 0.9]), 0.875)

    def test_auc_ignores_the_threshold(self):
        # every score above 0.5, so every prediction is FAKE, yet the ranking is perfect
        y = [REAL, REAL, FAKE, FAKE]
        m = evaluate(y, [FAKE] * 4, [0.6, 0.7, 0.8, 0.9])
        self.assertEqual(m["tn"], 0)
        self.assertEqual(m["auc"], 1.0)

    def test_auc_is_none_with_one_class(self):
        self.assertIsNone(evaluate([FAKE, FAKE], [FAKE, FAKE], [0.9, 0.8])["auc"])

    def test_no_auc_without_scores(self):
        self.assertNotIn("auc", evaluate([REAL, FAKE], [REAL, FAKE]))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            roc_auc([FAKE, FAKE], [0.1, 0.2])  # one class only
        with self.assertRaises(ValueError):
            roc_auc([FAKE, REAL], [0.1])

    def test_per_group_auc(self):
        y = [REAL, REAL, FAKE, FAKE, FAKE, FAKE]
        groups = ["real", "real", "sdxl", "sdxl", "dalle3", "dalle3"]
        scores = [0.2, 0.3, 0.9, 0.8, 0.1, 0.25]
        by_gen = evaluate_by_group(y, [REAL] * 6, groups, scores)
        self.assertEqual(by_gen["sdxl"]["auc"], 1.0)
        self.assertAlmostEqual(by_gen["dalle3"]["auc"], 0.25)  # 0.25 beats 0.2 only


if __name__ == "__main__":
    unittest.main()
