"""Signed, black-box temporal LIME, KernelSHAP, and RISE for the shared benchmark."""
import numpy as np
import torch
from original_utils import extract_features


def _generate_1d_rise_masks(n_masks, n_bins, cell_bins=5, p=0.5, seed=42):
    """Generate 1D temporally correlated binary RISE masks (Petsiuk et al., 2018)."""
    rng = np.random.default_rng(seed)
    grid_size = max(2, int(np.ceil(n_bins / cell_bins)))
    # Upsample coarse Bernoulli(p) grid with random sub-cell shift to avoid boundary artifacts.
    up_len = (grid_size + 1) * cell_bins
    grid = (rng.random((n_masks, grid_size)) < p).astype(np.float32)
    x_coarse = np.linspace(0.0, 1.0, grid_size)
    x_fine = np.linspace(0.0, 1.0, up_len)
    shifts = rng.integers(0, cell_bins, size=n_masks)
    masks = np.empty((n_masks, n_bins), dtype=np.float32)
    for k in range(n_masks):
        smooth = np.interp(x_fine, x_coarse, grid[k])
        start = shifts[k]
        cropped = smooth[start:start + n_bins]
        if len(cropped) < n_bins:
            cropped = np.pad(cropped, (0, n_bins - len(cropped)), mode='edge')
        masks[k] = (cropped >= 0.5).astype(np.float32)
    return masks


def make_explainer(method, model, scaler, budget=100):
    device = next(model.parameters()).device

    def explain(y, sr, target):
        parts = extract_features(y, sr, pool=False)
        calls = 0

        def predict(masks):
            nonlocal calls
            calls += len(masks)
            features = []
            for mask in masks:
                components = {k: v.copy() for k, v in parts.items()}
                for i in np.flatnonzero(mask < .5):
                    start, end = int(i*.1*sr)//512, int((i+1)*.1*sr)//512
                    for value in components.values():
                        value[:, start:end] = 0
                pooled = [np.r_[components[k].mean(1), components[k].std(1)]
                          for k in ('mfcc_all', 'mel', 'chroma', 'contrast', 'tonnetz')]
                for k in ('pitches', 'magnitudes'):
                    v = components[k]; v = v[v > 0]
                    pooled.append([v.mean(), v.std()] if v.size else [0, 0])
                features.append(np.concatenate(pooled))
            x = torch.tensor(scaler.transform(features), dtype=torch.float32, device=device)
            with torch.no_grad():
                return torch.softmax(model(x)[0], dim=1).cpu().numpy()

        if method == 'lime':
            from lime.lime_image import LimeImageExplainer
            result = LimeImageExplainer(random_state=42).explain_instance(
                np.ones((1, 100, 3)), lambda images: predict(images[:, 0, :, 0]),
                labels=(target,), top_labels=None, hide_color=0, num_samples=budget,
                num_features=100, random_seed=42,
                segmentation_fn=lambda _: np.arange(100).reshape(1, 100))
            scores = np.zeros(100)
            for i, weight in result.local_exp[target]:
                scores[i] = weight
        elif method == 'rise':
            masks = _generate_1d_rise_masks(budget, 100, cell_bins=5, p=0.5, seed=42)
            probs = predict(masks)[:, target]
            denom = masks.sum(axis=0)
            scores = np.divide(probs @ masks, denom, out=np.zeros(100, dtype=np.float64), where=denom > 0)
        else:
            import shap
            np.random.seed(42)
            # Include all-off and all-on endpoint evaluations in the nominal budget.
            kernel = shap.KernelExplainer(lambda masks: predict(masks)[:, target], np.zeros((1, 100)))
            scores = np.asarray(kernel.shap_values(np.ones((1, 100)), nsamples=budget-2,
                                                  l1_reg='num_features(10)', silent=True)).reshape(-1)
        return scores, calls
    return explain
