"""Shared gain/drop/runtime/RSS benchmark. No original SPASHTA files are edited."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np


def retained_mask(scores, fraction, samples):
    selected = np.argsort(-np.asarray(scores), kind='stable')[:max(1, round(len(scores)*fraction))]
    mask = np.zeros(samples, dtype=np.float32)
    for i in selected:
        mask[round(i*samples/len(scores)):round((i+1)*samples/len(scores))] = 1
    return mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['all', 'spashta', 'lime', 'shap', 'rise'], default='all')
    p.add_argument('--samples', type=int, default=20)
    p.add_argument('--budget', type=int, default=100)
    p.add_argument('--fraction', type=float, default=.2)
    p.add_argument('--manifest', type=Path, help="CSV with 'file' column")
    args = p.parse_args()
    if args.samples < 1 or args.budget < 100 or not 0 < args.fraction < 1:
        p.error('Require samples >= 1, budget >= 100 and 0 < fraction < 1')
    if args.method == 'all':
        for method in ('spashta', 'lime', 'shap', 'rise'):
            command = [sys.executable, '-u', __file__, '--method', method, '--samples', str(args.samples),
                       '--budget', str(args.budget), '--fraction', str(args.fraction)]
            if args.manifest:
                command += ['--manifest', str(args.manifest)]
            subprocess.run(command, check=True)
        return
    os.environ.setdefault('NUMBA_CACHE_DIR', str(Path('tmp/numba_cache').resolve()))
    import librosa
    import torch
    import psutil
    from sklearn.model_selection import train_test_split
    from validate_spashta_models import load_bigru_model, predict_bigru, spashta_bigru_explain
    from comparison_baselines import make_explainer
    torch.set_num_threads(4); torch.manual_seed(42); np.random.seed(42)
    model, scaler, encoder = load_bigru_model()
    files = sorted(Path('hindi_dataset').rglob('*.wav'))
    if args.manifest:
        files = [Path(r['file']) for r in csv.DictReader(args.manifest.open())]
    else:
        _, files = train_test_split(files, test_size=.2, random_state=42, stratify=[x.parent.name for x in files])
    files = files[:args.samples]
    if not files:
        raise ValueError('No evaluation recordings')
    adapter = make_explainer(args.method, model, scaler, args.budget) if args.method != 'spashta' else None

    def explain(y, base):
        if adapter:
            return adapter(y, 16000, int(base.argmax()))
        return spashta_bigru_explain(y, base, model, scaler, encoder, sr=16000)[0], 100

    def predict(y):
        return predict_bigru(y, 16000, model, scaler, encoder)[1]

    def synchronize():
        if next(model.parameters()).is_cuda:
            torch.cuda.synchronize()

    # Warm up every complete pipeline once; initialization cost is excluded for all.
    warm, _ = librosa.load(files[0], sr=16000)
    warm = librosa.util.fix_length(warm, size=160000)
    explain(warm, predict(warm))
    rows = []
    process = psutil.Process()
    for index, path in enumerate(files):
        print(f'{args.method} [{index+1}/{len(files)}] {path}', flush=True)
        y, _ = librosa.load(path, sr=16000)
        y = librosa.util.fix_length(y, size=160000)
        base = predict(y); target = int(base.argmax())
        synchronize()
        if next(model.parameters()).is_cuda:
            torch.cuda.reset_peak_memory_stats()
        rss_start = process.memory_info().rss
        peak = [rss_start]; stop = threading.Event()

        def monitor():
            while not stop.wait(.005):
                peak[0] = max(peak[0], process.memory_info().rss)

        sampler = threading.Thread(target=monitor); sampler.start()
        try:
            started = time.perf_counter()
            scores, calls = explain(y, base)
            synchronize(); elapsed = time.perf_counter()-started
            peak[0] = max(peak[0], process.memory_info().rss)
        finally:
            stop.set(); sampler.join()
        gpu_peak = torch.cuda.max_memory_allocated()/2**20 if next(model.parameters()).is_cuda else 0
        mask = retained_mask(scores, args.fraction, len(y))
        retained, deleted, empty = predict(y*mask), predict(y*(1-mask)), predict(np.zeros_like(y))
        rows.append(dict(file=str(path), method=args.method, target=str(encoder.classes_[target]),
            gain=float(retained[target]-empty[target]), drop=float(base[target]-deleted[target]),
            runtime_s=elapsed, peak_rss_mb=peak[0]/2**20, rss_increase_mb=(peak[0]-rss_start)/2**20,
            gpu_peak_allocated_mb=gpu_peak,
            model_evaluations=calls, retained_fraction=float(mask.mean())))
    out = Path('results/xai_comparison'); out.mkdir(parents=True, exist_ok=True)
    with (out/f'{args.method}_per_sample.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    metrics = ['gain', 'drop', 'runtime_s', 'peak_rss_mb', 'rss_increase_mb', 'gpu_peak_allocated_mb']
    summary = {k: {'mean':float(np.mean([r[k] for r in rows])),
                   'std':float(np.std([r[k] for r in rows], ddof=1)) if len(rows)>1 else None} for k in metrics}
    summary['protocol'] = dict(method=args.method, files=list(map(str, files)), budget=args.budget,
        gain='P(retained)-P(empty)', drop='P(original)-P(deleted)', retained_fraction=args.fraction,
        rank='descending signed attribution; stable ties; same exact top-k duration',
        evaluation='identical disjoint 100-ms waveform masks; no smoothing; fixed original class',
        shap_regularization='num_features(10)',
        baselines='black-box temporal LIME, KernelSHAP, and 1D RISE (cell_bins=5, p=0.5); same feature mask predictor; no heuristic SHAP projection',
        timing='warmed explanation including feature extraction; excludes shared baseline and fidelity scoring',
        memory='process RSS sampled every 5 ms; absolute and incremental peaks; model resident; allocator caching remains',
        budget_note='SPASHTA fixed at 100 windows; baselines nominal sample budget; actual evaluated inputs saved per row; queries have different batching costs',
        limitation='Existing file split is not verified speaker independent. Shared masking metrics still share assumptions with occlusion methods.')
    (out/f'{args.method}_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
