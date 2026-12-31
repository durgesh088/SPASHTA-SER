"""Checks for the threshold correction without loading research checkpoints."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import spashta_threshold_analysis as analysis


class ThresholdAnalysisTests(unittest.TestCase):
    def test_selections_are_nested_including_ties_and_negative_scores(self):
        importance = np.array([-0.2, 0, 0.1, 0.4, 0.4, 1.0])
        previous = np.ones(importance.size, dtype=bool)
        for threshold in [0.2, 0.4, 0.5, 0.6, 0.8]:
            selected = analysis.selection_steps(importance, threshold)
            self.assertFalse(np.any(selected & ~previous))
            previous = selected
        np.testing.assert_array_equal(
            analysis.selection_steps(importance, 0.4), [False, False, False, True, True, True]
        )

    def test_nonpositive_fallback_matches_unchanged_reconstruction(self):
        y = np.ones(64000)
        for importance in [np.zeros(40), -np.ones(40)]:
            for threshold in [0.2, 0.8]:
                self.assertTrue(analysis.selection_steps(importance, threshold).all())
                np.testing.assert_array_equal(analysis.reconstruct_audio(y, importance, threshold_ratio=threshold), y)
                np.testing.assert_array_equal(analysis.reconstruct_audio_inverse(y, importance, threshold_ratio=threshold), np.zeros_like(y))

    def test_batched_fixed_map_matches_independent_window_predictions(self):
        # Varying frame values expose incorrect temporal indexing and tail handling.
        spec = np.arange(501, dtype=np.float32).reshape(1, 1, 501) / 501

        class IdentityScaler:
            def transform(self, value):
                return value

        class SumClassifier(torch.nn.Module):
            def forward(self, x):
                score = x.sum(dim=(1, 2, 3)) / 100
                return torch.stack([score, -score], dim=1), None

        model = SumClassifier()
        baseline = torch.softmax(model(torch.tensor(spec[None]))[0], dim=1).numpy()[0]
        with patch.object(analysis, "DEVICE", torch.device("cpu")), patch.object(
            analysis, "extract_spectrogram_features", return_value=spec
        ), patch.object(model, "forward", wraps=model.forward) as forward:
            importance, runtime = analysis.compute_fixed_importance(
                np.zeros(64000), 16000, model, IdentityScaler(), 0, baseline
            )
            self.assertEqual(forward.call_count, 10)
        expected = []
        for start in range(0, 64000, 1600):
            masked = spec.copy()
            masked[:, :, start // 128:min(start + 8000, 64000) // 128] = 0
            prob = torch.softmax(model(torch.tensor(masked[None]))[0], dim=1).numpy()[0, 0]
            expected.append(baseline[0] - prob)
        self.assertEqual(len(importance), 40)
        self.assertGreaterEqual(runtime, 0)
        np.testing.assert_allclose(importance, expected, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
