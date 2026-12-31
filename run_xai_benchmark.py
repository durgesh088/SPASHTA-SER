"""Compare SPASHTA, LIME, KernelSHAP and RISE at 20% waveform retention on four models."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from pretrained_experiments.core import SR, STRIDE, WINDOW, explain, sha, spans
from pretrained_experiments.run import append, measured, save_json, source
from run_model_thresholds import CLASSICS, MANIFEST, ROOT, load_adapter, select_recordings, write_csv

MODELS = (*CLASSICS, 'indic')
METHODS = ('spashta', 'lime', 'shap', 'rise')
METRICS = ('gain', 'drop', 'runtime_s', 'peak_rss_mb', 'rss_increase_mb', 'model_evaluations')


def retention_mask(scores, length):
    """Rank signed scores and take a fifth of the waveform to the nearest sample."""
    bins = spans(length)
    scores = np.asarray(scores)
    if scores.shape != (len(bins),) or not np.isfinite(scores).all():
        raise ValueError('Expected one finite attribution per time bin.')
    remaining = round(length / 5)
    mask = np.zeros(length, dtype=bool)
    for index in np.argsort(-scores, kind='stable'):
        start, end = bins[index]
        take = min(end - start, remaining)
        mask[start:start + take] = True
        remaining -= take
        if not remaining:
            break
    return mask


def read_rows(log):
    return [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []


def run_pair(output, model, method, selected, budget):
    import librosa

    predict, _, labels, assets = load_adapter(model)
    folder = output / model / method
    folder.mkdir(parents=True, exist_ok=True)
    protocol = dict(model=model, method=method, model_files={str(path.relative_to(ROOT)): sha(path) for path in assets},
                    manifest_sha256=sha(MANIFEST), recordings=[row['file'] for row in selected],
                    code_hashes={str(path.relative_to(ROOT)): sha(path) for path in (
                        Path(__file__).resolve(), ROOT/'pretrained_experiments/core.py',
                        ROOT/'pretrained_experiments/run.py', ROOT/'run_model_thresholds.py')},
                    surrogate_budget=budget, seed=42, sample_rate=SR, device='CPU', torch_threads=4,
                    stride_samples=STRIDE, spashta_window_samples=WINDOW,
                    attribution='All explainers mask waveform samples before the same classifier preprocessing. SPASHTA scores overlapping windows by confidence drop. LIME and KernelSHAP use disjoint temporal bins. RISE applies smooth 1D randomly shifted upsampled masks (0.5 s coarse grid, p=0.5).',
                    retention='Round to the nearest sample at 20% of the unpadded waveform. Rank signed attributions descending with earlier bins first on ties. Take the start of the last selected bin when it needs trimming. No smoothing.',
                    fidelity='Gain = P(retain) - P(silence). Drop = P(clean) - P(delete). All probabilities refer to the original predicted class. Retain and delete masks are exact complements.',
                    compute='Each model/method has its own warmed process. Runtime and RSS measure explanation only. RSS includes the resident model and dependencies. Model calls count explanation queries, excluding common scoring and warm-up. SPASHTA uses one query per window; surrogate queries are budgeted separately.',
                    limitation='Pilot on speaker 7. Speaker overlap with training is unknown for the three original checkpoints. Shared zero masking may favor explainers that use occlusion.')
    protocol_path = folder / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
        raise ValueError(f'Existing protocol differs. Choose a fresh --output: {folder}')
    save_json(protocol_path, protocol)
    log = folder / 'records.jsonl'
    rows = read_rows(log)
    done = {row['file'] for row in rows}
    pending = [row for row in selected if row['file'] not in done]
    calls = 0

    def counted(audio):
        nonlocal calls
        calls += 1
        return predict(audio)

    if pending:
        # Warm one model prediction and method imports before timing the first clip.
        warm, _ = librosa.load(source(selected[0], ROOT), sr=SR)
        warm = warm[:SR]
        baseline = predict(warm)
        explain(method, warm, counted, int(baseline.argmax()), baseline, min(20, budget))

    for row in pending:
        print(f'{model}/{method} {len(rows)+1}/{len(selected)} {row["file"]}', flush=True)
        audio, _ = librosa.load(source(row, ROOT), sr=SR)
        baseline = predict(audio)
        target = int(baseline.argmax())
        calls = 0
        scores, timing = measured(lambda: explain(method, audio, counted, target, baseline, budget))
        mask = retention_mask(scores, len(audio))
        retain, delete = predict(audio * mask), predict(audio * ~mask)
        silence = predict(np.zeros_like(audio))
        result = dict(model=model, method=method, file=row['file'], truth=row['label'], target=str(labels[target]),
                      waveform_samples=len(audio), retained_samples=int(mask.sum()), retained_fraction=float(mask.mean()),
                      gain=float(retain[target] - silence[target]), drop=float(baseline[target] - delete[target]),
                      model_evaluations=calls, **timing)
        append(log, result)
        rows.append(result)

    write_csv(folder / 'per_recording.csv', rows)
    summary = dict(model=model, method=method, recordings=len(rows),
                   **{metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS})
    save_json(folder / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('all', *MODELS), default='all')
    parser.add_argument('--method', choices=('all', *METHODS), default='all')
    parser.add_argument('--budget', type=int, default=100, help='Nominal LIME/KernelSHAP queries per clip.')
    parser.add_argument('--limit', type=int, default=16, help='Use fewer clips for a smoke test only.')
    parser.add_argument('--output', type=Path, default=ROOT/'results/xai_four_models')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.budget < 20 or not 1 <= args.limit <= 16:
        parser.error('Use budget >=20 and a clip limit between 1 and 16.')
    output = args.output.resolve()
    os.chdir(ROOT)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT/'tmp/numba_cache'))
    selected = select_recordings()[:args.limit]
    if args.worker:
        run_pair(output, args.model, args.method, selected, args.budget)
        return

    models = MODELS if args.model == 'all' else (args.model,)
    methods = METHODS if args.method == 'all' else (args.method,)
    summaries = []
    for model in models:
        for method in methods:
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--worker', '--model', model,
                            '--method', method, '--output', str(output), '--budget', str(args.budget),
                            '--limit', str(args.limit)], check=True)
            summaries.append(json.loads((output/model/method/'summary.json').read_text(encoding='utf-8')))
    name = f'summary_{args.model}_{args.method}.csv'
    write_csv(output/name, summaries)
    with (output/name).open(newline='', encoding='utf-8') as stream:
        assert len(list(csv.DictReader(stream))) == len(models) * len(methods)
    print('Saved', output/name, flush=True)


if __name__ == '__main__':
    main()
