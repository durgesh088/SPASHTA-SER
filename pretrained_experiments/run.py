"""CPU-only classification, threshold, XAI comparison and input robustness."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pretrained_experiments.core import Predictor, SR, explain, spans, reconstruct, retained_mask, sha
from spashta_robustness import perturb, similarity


def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def rows_for(args):
    rows = list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    if sha(args.manifest)!=json.loads((args.model/'run_protocol.json').read_text())['manifest_sha256']:
        raise ValueError('Manifest differs from checkpoint training protocol.')
    selected = [r for r in rows if r['split']==args.split]
    # Stable stratified ordering; same file subset for every method/experiment.
    rng = np.random.default_rng(42); balanced = []
    groups = [[r for r in selected if r['label']==label] for label in sorted({r['label'] for r in selected})]
    for group in groups: rng.shuffle(group)
    for i in range(max(map(len,groups),default=0)):
        balanced.extend(group[i] for group in groups if i<len(group))
    return balanced


def source(row, root):
    path = root/row.get('source_file',row['file'])
    if not path.is_file(): path = root/row['file']
    if not path.is_file(): raise FileNotFoundError(path)
    if sha(path)!=row['sha256']: raise ValueError('Audio checksum mismatch: '+str(path))
    return path


def append(path, row):
    with path.open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row,allow_nan=False)+'\n'); stream.flush()


def finite(row):
    return {k:None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v for k,v in row.items()}


def measured(function):
    import psutil
    process = psutil.Process(); start_rss = process.memory_info().rss
    peak = [start_rss]; stop = threading.Event()
    def monitor():
        while not stop.wait(.005): peak[0] = max(peak[0],process.memory_info().rss)
    thread = threading.Thread(target=monitor); thread.start()
    try:
        started = time.perf_counter(); result = function(); elapsed = time.perf_counter()-started
        peak[0] = max(peak[0],process.memory_info().rss)
    finally:
        stop.set(); thread.join()
    return result,dict(runtime_s=elapsed,peak_rss_mb=peak[0]/2**20,rss_increase_mb=(peak[0]-start_rss)/2**20)


def summarize(folder, experiment):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for line in (folder/'records.jsonl').read_text().splitlines() if line]
    with (folder/'per_recording.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader(); writer.writerows(rows)
    if experiment=='classification':
        from sklearn.metrics import accuracy_score,f1_score,recall_score,confusion_matrix,ConfusionMatrixDisplay
        labels = json.loads((folder/'protocol.json').read_text())['labels']
        truth = [r['truth'] for r in rows]; pred = [r['prediction'] for r in rows]
        result = dict(recordings=len(rows),accuracy=accuracy_score(truth,pred),
            macro_f1=f1_score(truth,pred,labels=labels,average='macro',zero_division=0),
            uar=recall_score(truth,pred,labels=labels,average='macro',zero_division=0),
            confusion_matrix=confusion_matrix(truth,pred,labels=labels).tolist())
        fig,ax = plt.subplots(figsize=(9,8))
        ConfusionMatrixDisplay(np.array(result['confusion_matrix']),display_labels=labels).plot(ax=ax,xticks_rotation=45,colorbar=False)
        fig.tight_layout(); fig.savefig(folder/'confusion_matrix.png',dpi=180); plt.close(fig)
        save_json(folder/'summary.json',result); print(json.dumps(result,indent=2)); return
    keys = ['threshold'] if experiment=='threshold' else ['condition','level','preserved_only'] if experiment=='robustness' else ['method']
    metrics = ['gain','drop','retained_fraction'] if experiment=='threshold' else ['cosine','pearson','top20_iou'] if experiment=='robustness' else ['gain','drop','runtime_s','peak_rss_mb','rss_increase_mb','model_evaluations']
    if experiment=='robustness':
        rows = [dict(r,preserved_only=preserved) for r in rows for preserved in (False,True) if not preserved or r['prediction_preserved']]
    summary = []
    for group in sorted({tuple(r[k] for k in keys) for r in rows}):
        subset = [r for r in rows if tuple(r[k] for k in keys)==group]
        entry = dict(zip(keys,group)); entry['recordings'] = len({r['file'] for r in subset})
        for metric in metrics:
            # Average repeated perturbations within each recording first.
            values = []
            for file in sorted({r['file'] for r in subset}):
                valid = [r[metric] for r in subset if r['file']==file and r.get(metric) is not None]
                if valid: values.append(float(np.mean(valid)))
            entry[metric] = dict(mean=float(np.mean(values)) if values else None,
                std=float(np.std(values,ddof=1)) if len(values)>1 else None,valid_recordings=len(values))
        summary.append(entry)
    save_json(folder/'summary.json',summary)
    if experiment=='comparison':
        fig,axes = plt.subplots(2,3,figsize=(15,8),layout='constrained')
    else:
        fig,axes = plt.subplots(1,3,figsize=(15,4),layout='constrained')
    displayed = [r for r in summary if not r.get('preserved_only',False)]
    for ax,metric in zip(np.asarray(axes).reshape(-1),metrics):
        names = [' / '.join(str(r[k]) for k in keys if k!='preserved_only') for r in displayed]
        ax.bar(names,[r[metric]['mean'] if r[metric]['mean'] is not None else np.nan for r in displayed])
        ax.set_title(metric); ax.tick_params(axis='x',rotation=45)
    fig.savefig(folder/'summary.png',dpi=180); plt.close(fig)
    print('Saved summaries and graphs:',folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=ROOT/'models/indicwav2vec_weighted_control_seed42')
    p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('manifest.csv'))
    p.add_argument('--data-root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,default=ROOT/'results/indicwav2vec_cpu')
    p.add_argument('--experiment',choices=['preflight','classification','threshold','comparison','robustness','all'],default='preflight')
    p.add_argument('--method',choices=['all','spashta','lime','shap'],default='all')
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--samples',type=int,default=16,help='XAI recordings; classification evaluates complete split')
    p.add_argument('--budget',type=int,default=100)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--threads',type=int,default=4)
    a = p.parse_args()
    if min(a.samples,a.repeats,a.threads)<1 or a.budget<20: p.error('Positive counts and budget >=20 required.')
    os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'tmp/numba_cache'))
    required = ['best_model/config.json','best_model/preprocessor_config.json','run_protocol.json','best_epoch.json','best_model_hashes.json']
    missing = [str(a.model/name) for name in required if not (a.model/name).is_file()]
    if missing:
        p.error('Checkpoint is not downloaded. See pretrained_experiments/SETUP.txt. Missing: '+', '.join(missing))
    rows = rows_for(a)
    if not rows: p.error('No recordings for requested split.')
    for row in rows: source(row,a.data_root)
    if a.experiment=='all' or (a.experiment in ['comparison','robustness'] and a.method=='all'):
        experiments = ['classification','threshold','comparison','robustness'] if a.experiment=='all' else [a.experiment]
        for experiment in experiments:
            for method in (['spashta','lime','shap'] if experiment in ['comparison','robustness'] else ['spashta']):
                cmd = [sys.executable,'-u',__file__,'--model',str(a.model),'--manifest',str(a.manifest),
                    '--data-root',str(a.data_root),'--output',str(a.output),'--experiment',experiment,
                    '--method',method,'--split',a.split,'--samples',str(a.samples),'--budget',str(a.budget),
                    '--repeats',str(a.repeats),'--threads',str(a.threads)]
                subprocess.run(cmd,check=True)
        return
    predict = Predictor(a.model,a.threads)
    if predict.protocol['dataset_audit_sha256']!=sha(a.manifest.with_name('dataset_audit.json')):
        raise ValueError('Dataset audit differs from checkpoint.')
    import librosa
    def load(row): return librosa.load(source(row,a.data_root),sr=SR,mono=True)[0]
    warm = load(rows[0]); probs = predict(warm)
    if a.experiment=='preflight':
        print('PASS: saved model hashes, manifest, audio hashes, label order and CPU inference.')
        print('CPU seconds for first waveform:',len(warm)/SR,'Prediction:',predict.labels[int(probs.argmax())]); return
    folder = a.output/a.split/a.experiment
    if a.experiment in ['comparison','robustness']: folder /= a.method
    folder.mkdir(parents=True,exist_ok=True)
    protocol = dict(experiment=a.experiment,method=a.method,model=str(a.model.resolve()),
        checkpoint_hashes=json.loads((a.model/'best_model_hashes.json').read_text()),
        best_epoch=json.loads((a.model/'best_epoch.json').read_text())['epoch'],
        manifest_sha256=sha(a.manifest),labels=predict.labels,split=a.split,
        files=[r['source_file'] for r in (rows if a.experiment=='classification' else rows[:a.samples])],
        budget=a.budget,repeats=a.repeats,threads=a.threads,seed=42,device='cpu',precision='float32',
        source_hashes={f.name:sha(f) for f in [Path(__file__),Path(__file__).with_name('core.py'),ROOT/'spashta_robustness.py']},
        preprocessing='Saved feature extractor; 16 kHz mono full waveform; no ten-second padding/truncation',
        adaptation='SPASHTA 0.5s zero waveform occlusion / 0.1s stride; historical baselines used engineered-feature occlusion. Original SPASHTA files unchanged.',
        comparison='Signed rankings; same exact top-20% temporal bins; no smoothing; gain=P(retain)-P(empty), drop=P(clean)-P(delete). Same mask predictor for LIME/KernelSHAP.',
        threshold='One importance map across tau .2/.4/.5/.6/.8; original equal-step reconstruction and 1000-sample smoothing; no-positive fallback preserved.',
        robustness='Fixed clean predicted class; noise30/20/10dB x repeats, gain+-3dB, shift+-100ms aligned; signed temporal attributions for ALL methods, including native temporal KernelSHAP.',
        budget_note='SPASHTA natural sliding-window query count; LIME/SHAP nominal budget; actual counts saved. Different overlapping vs disjoint masking assumptions remain.',
        memory='Resident-model process RSS sampled 5ms, warmed pipeline; incremental peak subject to allocator reuse.',
        limitation='Validation speaker 7 and test speaker 8 already informed development. Exploratory, not a fresh independent test.')
    import importlib.metadata
    protocol['versions'] = {name:importlib.metadata.version(name) for name in
                            ['torch','transformers','numpy','librosa','lime','shap','psutil']}
    protocol_path = folder/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise ValueError('Existing experiment protocol differs. Use a new output directory.')
    save_json(protocol_path,protocol)
    log = folder/'records.jsonl'
    previous = [json.loads(line) for line in log.read_text().splitlines() if line] if log.exists() else []
    done = {r['key'] for r in previous}
    if a.experiment in ['comparison','robustness']:
        print('Warming explanation pipeline...',flush=True)
        explain(a.method,warm,predict,int(probs.argmax()),probs,a.budget)
    for index,row in enumerate(rows if a.experiment=='classification' else rows[:a.samples]):
        file = row['source_file']; print(f'{a.experiment}/{a.method} [{index+1}] {file}',flush=True)
        if a.experiment in ['classification','comparison'] and file in done: continue
        y = load(row); base = predict(y); target = int(base.argmax())
        common = dict(file=file,target=predict.labels[target],truth=row['label'],prediction=predict.labels[target])
        if a.experiment=='classification':
            append(log,dict(key=file,probabilities=base.tolist(),**common)); continue
        if a.experiment=='comparison':
            before = predict.calls
            scores,timing = measured(lambda: explain(a.method,y,predict,target,base,a.budget))
            calls = predict.calls-before
            mask = retained_mask(scores,len(y)); retained = predict(y*mask); deleted = predict(y*(1-mask)); empty = predict(np.zeros_like(y))
            append(log,dict(key=file,method=a.method,gain=float(retained[target]-empty[target]),
                drop=float(base[target]-deleted[target]),model_evaluations=calls,retained_fraction=float(mask.mean()),**timing,**common)); continue
        cache = folder/(sha(source(row,a.data_root))[:20]+'.npz')
        if cache.exists():
            with np.load(cache) as saved: clean = saved['scores']; runtime = float(saved['runtime_s'])
        else:
            started = time.perf_counter(); clean = explain('spashta' if a.experiment=='threshold' else a.method,y,predict,target,base,a.budget)
            runtime = time.perf_counter()-started
            np.savez(cache,scores=clean,runtime_s=runtime,probabilities=base,target=target)
        if a.experiment=='threshold':
            empty = predict(np.zeros_like(y))
            import matplotlib.pyplot as plt
            fig,axes = plt.subplots(2,1,figsize=(10,5),layout='constrained')
            axes[0].plot(np.arange(len(y))/SR,y,linewidth=.5)
            axes[0].set_ylabel('Waveform'); axes[0].set_title(row['label']+' | predicted '+predict.labels[target])
            axes[1].plot(np.arange(len(clean))*.1,clean)
            axes[1].set_xlabel('Time (s)'); axes[1].set_ylabel('Signed confidence drop')
            fig.savefig(folder/(cache.stem+'_explanation.png'),dpi=180); plt.close(fig)
            for threshold in [.2,.4,.5,.6,.8]:
                key = f'{file}|{threshold}'
                if key in done: continue
                retain = reconstruct(y,clean,threshold); delete = reconstruct(y,clean,threshold,True)
                selected = np.ones(len(clean),bool) if clean.max()<=0 else clean>=threshold*clean.max()
                append(log,dict(key=key,threshold=threshold,gain=float(predict(retain)[target]-empty[target]),
                    drop=float(base[target]-predict(delete)[target]),retained_fraction=float(selected.mean()),shared_explanation_runtime_s=runtime,**common))
                if threshold==.6:
                    import soundfile as sf
                    sf.write(folder/(cache.stem+'_original.wav'),y,SR,subtype='FLOAT')
                    sf.write(folder/(cache.stem+'_retained.wav'),retain,SR,subtype='FLOAT')
                    sf.write(folder/(cache.stem+'_deleted.wav'),delete,SR,subtype='FLOAT')
        else:
            for kind,level in [('noise',v) for v in [30,20,10]]+[('gain',v) for v in [-3,3]]+[('shift',v) for v in [-100,100]]:
                for repeat in range(a.repeats if kind=='noise' else 1):
                    key = f'{file}|{kind}|{level}|{repeat}'
                    if key in done: continue
                    print(f'  {kind} {level} repeat {repeat+1}',flush=True)
                    changed = perturb(y,kind,level,np.random.default_rng(42+index*100+repeat),SR)
                    prob = predict(changed); attr = explain(a.method,changed,predict,target,prob,a.budget)
                    left,right = clean,attr
                    if kind=='shift':
                        shift = round(level/100)
                        left,right = (clean[:-shift],attr[shift:]) if shift>0 else (clean[-shift:],attr[:shift])
                    append(log,finite(dict(key=key,condition=kind,level=level,repeat=repeat,
                        prediction_preserved=bool(prob.argmax()==target),confidence_change=float(prob[target]-base[target]),
                        **similarity(left,right),**common)))
    summarize(folder,a.experiment)


if __name__=='__main__': main()
