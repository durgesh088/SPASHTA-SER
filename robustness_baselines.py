"""LIME/GradientSHAP adapters for matched input-robustness experiments."""
import numpy as np
import torch
from original_utils import extract_features


def make_explainer(method, model, scaler, background_audio, budget=250):
    device = next(model.parameters()).device

    def predict(features):
        x = torch.tensor(scaler.transform(np.asarray(features)), dtype=torch.float32, device=device)
        with torch.no_grad():
            return torch.softmax(model(x)[0], dim=1).cpu().numpy()

    if method == 'lime':
        from lime.lime_image import LimeImageExplainer

        def explain(y, sr, target):
            components = extract_features(y, sr, pool=False)

            def classify(images):
                features = []
                for mask in images[:, 0, :, 0]:
                    parts = {key: value.copy() for key, value in components.items()}
                    for index in np.flatnonzero(mask < .5):
                        start = int(index*.1*sr)//512
                        end = int(min(index*.1+.5, 10)*sr)//512
                        for value in parts.values():
                            value[:, start:end] = 0
                    pooled = [np.r_[v.mean(axis=1), v.std(axis=1)] for key, v in parts.items()
                              if key not in ('pitches', 'magnitudes')]
                    for key in ('pitches', 'magnitudes'):
                        positive = parts[key][parts[key] > 0]
                        pooled.append([positive.mean(), positive.std()] if positive.size else [0, 0])
                    features.append(np.concatenate(pooled))
                return predict(features)

            # A fresh object fixes sampling randomness across paired input comparisons.
            explanation = LimeImageExplainer(random_state=42).explain_instance(
                np.ones((1, 100, 3)), classify, labels=(target,), top_labels=None,
                hide_color=0, num_samples=budget, random_seed=42,
                segmentation_fn=lambda _: np.arange(100).reshape(1, 100))
            importance = np.zeros(100)
            for index, weight in explanation.local_exp[target]:
                importance[index] = abs(weight)
            return importance
        return explain

    import shap

    class Logits(torch.nn.Module):
        def forward(self, x):
            return model(x)[0]

    background = scaler.transform([extract_features(y, 16000) for y in background_audio])
    explainer = shap.GradientExplainer(Logits(), torch.tensor(background, dtype=torch.float32, device=device))

    def explain(y, sr, target):
        features = extract_features(y, sr)
        x = torch.tensor(scaler.transform(features[None]), dtype=torch.float32, device=device)
        np.random.seed(42); torch.manual_seed(42)
        values = explainer.shap_values(x, nsamples=budget, rseed=42)
        attribution = np.abs(values[target][0] if isinstance(values, list) else values[0, :, target])
        parts = extract_features(y, sr, pool=False)
        frames = parts['mfcc_all'].shape[1]
        temporal = np.zeros(frames)
        offset = 0
        # Preserve the existing benchmark's heuristic pooled-feature-to-time projection.
        for key in ('mfcc_all', 'mel', 'chroma', 'contrast', 'tonnetz'):
            matrix = parts[key]; count = len(matrix)
            for j, row in enumerate(matrix):
                for weight, basis in ((attribution[offset+j], np.abs(row)),
                                      (attribution[offset+count+j], np.abs(row-row.mean()))):
                    total = basis.sum()
                    if total > 0:
                        temporal += weight*basis/total
            offset += 2*count
        temporal += attribution[370:374].sum()/frames
        return np.array([temporal[int(i*.1*sr)//512:int((i+1)*.1*sr)//512].sum() for i in range(100)])
    return explain
