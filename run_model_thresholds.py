"""Run a matched recording threshold sweep using the saved SER classifiers."""
import argparse
import csv
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

from pretrained_experiments.core import SR, STRIDE, Predictor, explain, sha, spans
from pretrained_experiments.run import source

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'pretrained_experiments/manifest.csv'
INDIC = ROOT / 'models/indicwav2vec_weighted_control_seed42'
THRESHOLDS = (.2, .4, .6, .8)
CLASSICS = {'bigru': 'original', 'cnn_lstm': 'cnn_lstm', 'se_resnet': 'se_resnet'}


def load_adapter(name):
    if name == 'indic':
        predict = Predictor(INDIC)
        if predict.protocol['manifest_sha256'] != sha(MANIFEST):
            raise ValueError('Indic checkpoint and validation manifest do not match.')
        assets = [p for p in (INDIC / 'best_model').iterdir() if p.is_file()]
        return predict, partial(explain, 'spashta'), predict.labels, assets

    import torch
    import validate_spashta_models as legacy

    torch.set_num_threads(4)
    legacy.DEVICE = torch.device('cpu')
    # The original scaler was serialized by a training script as __main__.
    setattr(sys.modules['__main__'], 'SpectrogramScaler', legacy.SpectrogramScaler)
    model, scaler, encoder = getattr(legacy, f'load_{name}_model')()
    inference = getattr(legacy, f'predict_{name}')

    def predict(audio):
        return inference(audio, SR, model, scaler, encoder)[1]

    def attribute(audio, predict, target, base):
        if name == 'se_resnet':
            # Small inference batches avoid a large stack of activations.
            from spashta_threshold_analysis import compute_fixed_importance

            peak = np.abs(audio).max()
            normalized = audio / peak if peak else audio
            scores, _ = compute_fixed_importance(normalized, SR, model, scaler, target, base)
        else:
            fn = getattr(legacy, f'spashta_{name}_explain')
            scores, _ = fn(audio, base, model, scaler, encoder, sr=SR)
        # Legacy explainers can internally pad the input. Exclude windows
        # starting beyond the original recording from the reconstruction.
        return scores[:len(spans(len(audio)))]

    prefix = CLASSICS[name]
    assets = [ROOT / f'{prefix}_{suffix}' for suffix in ('best_model.pt', 'scaler.pkl', 'label_encoder.pkl')]
    return predict, attribute, encoder.classes_, assets


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_recordings():
    with MANIFEST.open(encoding='utf-8-sig') as stream:
        pool = [row for row in csv.DictReader(stream) if row['split'] == 'validation']
    rng = np.random.default_rng(42)
    selected = []
    for label in sorted({row['label'] for row in pool}):
        group = [row for row in pool if row['label'] == label]
        selected.extend(group[i] for i in rng.choice(len(group), 2, replace=False))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=[*CLASSICS, 'indic'], required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / 'tmp/numba_cache'))
    selected = select_recordings()
    predict, attribute, labels, assets = load_adapter(args.model)
    import librosa

    folder = ROOT / 'results/threshold_four_models' / args.model
    folder.mkdir(parents=True, exist_ok=True)
    rows, maps = [], {}
    for index, sample in enumerate(selected, 1):
        print(f'{args.model} {index}/{len(selected)} {sample["file"]}', flush=True)
        y, _ = librosa.load(source(sample, ROOT), sr=SR)
        base, empty = predict(y), predict(np.zeros_like(y))
        target = int(base.argmax())
        scores = np.asarray(attribute(y, predict, target, base))
        bins = spans(len(y))
        if len(scores) != len(bins) or not np.isfinite(scores).all():
            raise ValueError('Invalid attribution map for ' + sample['file'])
        maps[f'sample_{index:02d}'] = scores
        no_positive = scores.max() <= 0
        for threshold in THRESHOLDS:
            keep = np.ones(len(scores), dtype=bool) if no_positive else scores >= threshold * scores.max()
            mask = np.repeat(keep, STRIDE)[:len(y)].astype(np.float32)
            kernel = np.ones(1000) / 1000
            retained = y * np.convolve(mask, kernel, mode='same')
            deleted = y * np.convolve(1 - mask, kernel, mode='same')
            if no_positive:
                retained = y
            pr, pd = predict(retained), predict(deleted)
            rows.append(dict(file=sample['file'], truth=sample['label'], target=str(labels[target]),
                             threshold=threshold, retained_pct=100*float(mask.mean()),
                             gain=float(pr[target]-empty[target]), drop=float(base[target]-pd[target]),
                             target_preserved=int(pr.argmax()==target), no_positive=int(no_positive)))
    write_csv(folder / 'per_recording.csv', rows)
    np.savez(folder / 'attributions.npz', **maps)
    metrics = ('retained_pct', 'gain', 'drop', 'target_preserved', 'no_positive')
    summary = [dict(model=args.model, threshold=t, recordings=len(selected), **{
        key: float(np.mean([r[key] for r in rows if r['threshold']==t])) for key in metrics}) for t in THRESHOLDS]
    write_csv(folder / 'summary.csv', summary)
    protocol = dict(manifest_sha256=sha(MANIFEST), files=[r['file'] for r in selected],
                    model_files={str(p.relative_to(ROOT)): sha(p) for p in assets},
                    thresholds=THRESHOLDS, seed=42, validation_speaker=7, recordings_per_emotion=2,
                    window_seconds=.5, stride_seconds=.1, smoothing_samples=1000,
                    occlusion='waveform' if args.model=='indic' else 'engineered features',
                    retention='Fraction of original audio samples selected before smoothing; 100 ms bins with a short final bin.',
                    gain='P(target | retained) - P(target | silence)',
                    drop='P(target | original) - P(target | deleted)',
                    target='Original predicted class; one fixed importance map per recording.',
                    limitation='Speaker independence is verified for the Indic split only; classic checkpoint training overlap is unknown.')
    (folder / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print('Saved', folder / 'summary.csv', flush=True)


if __name__ == '__main__':
    main()
