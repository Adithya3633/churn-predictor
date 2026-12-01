import unittest

from churn.impact import build_threshold_curve, metrics_at_threshold


class ImpactTests(unittest.TestCase):
    def test_threshold_metrics_match_cutoff_predictions(self):
        curve, prevalence = build_threshold_curve(
            [1, 0, 1, 0],
            [0.9, 0.8, 0.7, 0.2],
            0.75,
        )
        at_cutoff = metrics_at_threshold(curve, 0.75)
        at_zero = metrics_at_threshold(curve, 0)

        self.assertAlmostEqual(prevalence, 0.5)
        self.assertEqual(at_cutoff["threshold"], 0.75)
        self.assertEqual(at_cutoff["precision"], 0.5)
        self.assertEqual(at_cutoff["recall"], 0.5)
        self.assertEqual(at_cutoff["predicted_positive_rate"], 0.5)
        self.assertEqual(at_zero["recall"], 1.0)
        self.assertEqual(at_zero["predicted_positive_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
