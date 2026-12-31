"""Input robustness of unchanged SPASHTA on the original CNN-BiGRU backbone.
Run: python spashta_robustness.py --samples 20 --repeats 3
Optional --manifest: CSV with a 'file' column for a verified held-out set.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np


def perturb(y, kind, level, rng, sr=16000):
    if kind == 'noise':
        noise = rng.normal(size=len(y))
        noise *= np.sqrt(np.mean(y*y)) / (np.sqrt(np.mean(noise*noise)) * 10**(level/20) + 1e-12)
        return (y + noise).astype(np.float32)
    if kind == 'gain':
        return (y * 10**(level/20)).astype(np.float32)  # float waveform: no clipping
    shift = round(level * sr / 1000)
    out = np.zeros_like(y)
    if shift > 0:
        out[shift:] = y[:-shift]
    elif shift < 0:
        out[:shift] = y[-shift:]
    else:
        out[:] = y
    return out


def similarity(a, b):
    cosine = np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b)) if np.linalg.norm(a)*np.linalg.norm(b) else np.nan
    pearson = np.corrcoef(a, b)[0, 1] if np.std(a) > 1e-12 and np.std(b) > 1e-12 else np.nan
    k = max(1, int(np.ceil(len(a)*0.2)))
    x, z = set(np.argsort(a, kind='stable')[-k:]), set(np.argsort(b, kind='stable')[-k:])
    iou = len(x & z)/len(x | z) if np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12 else np.nan
    return dict(cosine=float(cosine), pearson=float(pearson), top20_iou=float(iou))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['spashta', 'lime', 'shap'], default='spashta')
    parser.add_argument('--budget', type=int, default=250)
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.repeats < 1:
        parser.error('samples and repeats must be positive')
    os.environ.setdefault('NUMBA_CACHE_DIR', str(Path('tmp/numba_cache').resolve()))
    import librosa
    import torch
    from sklearn.model_selection import train_test_split
    from validate_spashta_models import load_bigru_model, predict_bigru, spashta_bigru_explain
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    model, scaler, encoder = load_bigru_model()
    files = sorted(Path('hindi_dataset').rglob('*.wav'))
    if args.manifest:
        files = [Path(r['file']) for r in csv.DictReader(args.manifest.open())]
    else:
        _, files = train_test_split(files, test_size=.2, random_state=42, stratify=[p.parent.name for p in files])
    files = files[:args.samples]
    baseline_explain = None
    background_paths = []
    if args.method != 'spashta':
        from robustness_baselines import make_explainer
        pool = [p for p in sorted(Path('hindi_dataset').rglob('*.wav')) if p not in files]
        _, background_paths = train_test_split(pool, test_size=15, random_state=42, stratify=[p.parent.name for p in pool])
        background_audio = [librosa.load(p, sr=16000)[0] for p in background_paths] if args.method == 'shap' else []
        baseline_explain = make_explainer(args.method, model, scaler, background_audio, args.budget)

    def explain(audio, probabilities, target):
        if baseline_explain is not None:
            return baseline_explain(audio, 16000, target)
        fixed = np.full_like(probabilities, -np.inf); fixed[target] = probabilities[target]
        return spashta_bigru_explain(audio, fixed, model, scaler, encoder, sr=16000)[0]

    conditions = [('noise', v) for v in (30, 20, 10)] + [('gain', v) for v in (-3, 3)] + [('shift', v) for v in (-100, 100)]
    rows = []
    for index, path in enumerate(files):
        print(f'[{index+1}/{len(files)}] {path}', flush=True)
        y, sr = librosa.load(path, sr=16000)
        y = librosa.util.fix_length(y, size=sr*10)
        _, base = predict_bigru(y, sr, model, scaler, encoder)
        target = int(base.argmax())
        clean = explain(y, base, target)
        for kind, level in conditions:
            for repeat in range(args.repeats if kind == 'noise' else 1):
                changed = perturb(y, kind, level, np.random.default_rng(42+index*100+repeat))
                _, prob = predict_bigru(changed, sr, model, scaler, encoder)
                # Keep original class, while using the changed input's confidence baseline.
                attr = explain(changed, prob, target)
                a, b = clean, attr
                if kind == 'shift':
                    bins = round(level/100)  # 100-ms attribution stride
                    a, b = (clean[:-bins], attr[bins:]) if bins > 0 else (clean[-bins:], attr[:bins])
                rows.append(dict(file=str(path), condition=kind, level=level, repeat=repeat,
                                 target=str(encoder.classes_[target]), prediction_preserved=bool(prob.argmax()==target),
                                 confidence_change=float(prob[target]-base[target]), **similarity(a, b)))
    out = Path('results/robustness' if args.method == 'spashta' else f'results/robustness_{args.method}'); out.mkdir(parents=True, exist_ok=True)
    with (out/'per_sample.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = []
    for kind, level in conditions:
        subset = [r for r in rows if r['condition']==kind and r['level']==level]
        # Average noise repeats within each recording before calculating uncertainty.
        for stable in (False, True):
            selected = [r for r in subset if not stable or r['prediction_preserved']]
            for metric in ('cosine', 'pearson', 'top20_iou'):
                values = [np.mean([r[metric] for r in selected if r['file']==str(p) and np.isfinite(r[metric])])
                          for p in files if any(r['file']==str(p) and np.isfinite(r[metric]) for r in selected)]
                summary.append(dict(condition=kind, level=level, preserved_only=stable, metric=metric,
                                    recordings=len(values), mean=float(np.mean(values)) if values else None,
                                    std=float(np.std(values, ddof=1)) if len(values)>1 else None))
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    (out/'protocol.json').write_text(json.dumps(dict(files=list(map(str, files)), seed=42, repeats=args.repeats,
        method=args.method, budget=args.budget, explainer_seed=42,
        background_files=list(map(str, background_paths)),
        attribution='signed SPASHTA; absolute LIME/SHAP weights, as in existing benchmark',
        shap_projection='heuristic pooled-feature-to-time projection; not native temporal SHAP',
        backbone='original CNN-BiGRU-Attention', window_seconds=.5, stride_seconds=.1,
        target='fixed clean predicted class', shift_alignment='inverse shift; discard unmatched boundary bins',
        undefined_metrics='NaN in CSV; excluded with valid recording counts in summary',
        limitation='Fallback file split is not a verified speaker-independent holdout; use --manifest.'), indent=2))
    print(out)


if __name__ == '__main__':
    main()
