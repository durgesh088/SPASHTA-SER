"""Unit tests for 1D temporal RISE explainability (feature-level and waveform-level)."""
import unittest
import numpy as np

from comparison_baselines import _generate_1d_rise_masks
from pretrained_experiments.core import _rise_1d_masks, explain


class RiseExplainerTests(unittest.TestCase):
    def test_feature_rise_masks_shape_range_and_determinism(self):
        m1 = _generate_1d_rise_masks(n_masks=100, n_bins=100, cell_bins=5, p=0.5, seed=42)
        m2 = _generate_1d_rise_masks(n_masks=100, n_bins=100, cell_bins=5, p=0.5, seed=42)
        self.assertEqual(m1.shape, (100, 100))
        self.assertTrue(np.all((m1 == 0.0) | (m1 == 1.0)))
        np.testing.assert_array_equal(m1, m2)
        # With p=0.5, mean coverage should stay reasonably close to 0.5.
        self.assertGreater(m1.mean(), 0.35)
        self.assertLess(m1.mean(), 0.65)

    def test_waveform_rise_masks_smooth_and_bounded(self):
        masks = _rise_1d_masks(n_masks=50, n_bins=30, cell_bins=5, p=0.5, seed=42)
        self.assertEqual(masks.shape, (50, 30))
        self.assertTrue(np.all((masks >= 0.0) & (masks <= 1.0)))
        self.assertTrue(np.isfinite(masks).all())

    def test_waveform_rise_identifies_salient_region_and_respects_budget(self):
        # 2-second synthetic audio (20 bins of 100 ms); signal lives in bins 4..8 (0.4s..0.9s).
        y = np.ones(32000, dtype=np.float32)
        original = y.copy()
        calls = []

        def predict(audio):
            calls.append(1)
            salient_energy = float(np.mean(audio[6400:14400]))
            p = 0.1 + 0.8 * salient_energy
            return np.array([p, 1.0 - p], dtype=np.float64)

        base = predict(y)
        calls.clear()
        scores = explain('rise', y, predict, target=0, base=base, budget=100)

        self.assertEqual(len(calls), 100)
        self.assertEqual(scores.shape, (20,))
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(y, original)
        # Mean score inside salient bins (4..8) must exceed background bins (12..19).
        self.assertGreater(scores[4:9].mean(), scores[12:].mean())


if __name__ == '__main__':
    unittest.main()
