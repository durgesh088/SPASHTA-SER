"""CPU model adapter and temporal explanations for the saved Indic SER model."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

SR = 16000
STRIDE = 1600
WINDOW = 8000


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def spans(length):
    return [(start, min(start+STRIDE, length)) for start in range(0,length,STRIDE)]


def retained_mask(scores, length, fraction=.2):
    bins = spans(length)
    if len(scores) != len(bins):
        raise ValueError('Attribution length differs from waveform bins.')
    chosen = np.argsort(-np.asarray(scores), kind='stable')[:max(1,math.ceil(len(scores)*fraction))]
    mask = np.zeros(length,dtype=np.float32)
    for index in chosen:
        start,end = bins[index]; mask[start:end] = 1
    return mask


def reconstruct(y, scores, threshold, inverse=False):
    """Existing SPASHTA threshold/fallback/smoothing rule; no core files edited."""
    scores = np.asarray(scores)
    if not len(scores) or scores.max() <= 0:
        return np.zeros_like(y) if inverse else y.copy()
    selected = scores < threshold*scores.max() if inverse else scores >= threshold*scores.max()
    # Preserve the historical equal-step reconstruction convention explicitly.
    width = max(1,len(y)//len(scores)); mask = np.zeros_like(y)
    for i,value in enumerate(selected):
        mask[i*width:min((i+1)*width,len(y))] = value
    return (y*np.convolve(mask,np.ones(1000)/1000,mode='same')).astype(np.float32)


class Predictor:
    def __init__(self, run, threads=4):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        run = Path(run).resolve()
        self.run = run
        self.protocol = json.loads((run/'run_protocol.json').read_text())
        hashes = json.loads((run/'best_model_hashes.json').read_text())
        for name,digest in hashes.items():
            path = (run/'best_model'/name).resolve()
            if path.parent != (run/'best_model').resolve() or sha(path)!=digest:
                raise ValueError('Checkpoint checksum mismatch: '+name)
        torch.set_num_threads(threads)
        self.extractor = AutoFeatureExtractor.from_pretrained(run/'best_model',local_files_only=True)
        self.model = AutoModelForAudioClassification.from_pretrained(
            run/'best_model',local_files_only=True,attn_implementation='eager').float().cpu().eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if self.labels != ['anger','disgust','fear','happy','neutral','sad','sarcastic','surprise']:
            raise ValueError('Unexpected saved label order: '+str(self.labels))
        self.calls = 0

    def __call__(self, y):
        import torch
        y = np.asarray(y,dtype=np.float32)
        if y.ndim!=1 or len(y)<1000 or not np.isfinite(y).all():
            raise ValueError('Expected finite mono audio, at least 1000 samples.')
        inputs = self.extractor(y,sampling_rate=SR,return_attention_mask=True,return_tensors='pt')
        with torch.inference_mode():
            result = self.model(**inputs).logits.softmax(-1)[0].numpy()
        self.calls += 1
        return result


def _rise_1d_masks(n_masks, n_bins, cell_bins=5, p=0.5, seed=42):
    """Smooth 1D upsampled RISE masks (Petsiuk et al., 2018) over temporal bins."""
    rng = np.random.default_rng(seed)
    grid_size = max(2, int(math.ceil(n_bins / cell_bins)))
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
        masks[k] = cropped
    return masks


def explain(method, y, predict, target, base, budget=100):
    """Signed temporal attributions, fixed target and zero-occlusion reference."""
    bins = spans(len(y))
    count = len(bins)
    if method=='spashta':
        scores = []
        for start in range(0,len(y),STRIDE):
            masked = y.copy(); masked[start:start+WINDOW] = 0
            scores.append(base[target]-predict(masked)[target])
        return np.asarray(scores)

    if method=='rise':
        # Continuous smooth 1D RISE masks multiplied onto waveform bins.
        masks = _rise_1d_masks(budget, count, cell_bins=max(1, WINDOW // STRIDE), p=0.5, seed=42)
        weights = np.empty(budget, dtype=np.float64)
        for k, mask in enumerate(masks):
            changed = y.copy()
            for i, (start, end) in enumerate(bins):
                changed[start:end] *= mask[i]
            weights[k] = predict(changed)[target]
        denom = masks.sum(axis=0)
        return np.divide(weights @ masks, denom, out=np.zeros(count, dtype=np.float64), where=denom > 0)

    def mask_predict(masks):
        output = []
        for mask in masks:
            changed = y.copy()
            for i,(start,end) in enumerate(bins):
                if mask[i]<.5: changed[start:end] = 0
            output.append(predict(changed))
        return np.array(output)

    if method=='lime':
        from lime.lime_image import LimeImageExplainer
        result = LimeImageExplainer(random_state=42).explain_instance(
            np.ones((1,count,3)),lambda images: mask_predict(images[:,0,:,0]),
            labels=(target,),top_labels=None,hide_color=0,num_samples=budget,
            num_features=count,random_seed=42,
            segmentation_fn=lambda _: np.arange(count).reshape(1,count))
        scores = np.zeros(count)
        for index,weight in result.local_exp[target]: scores[index] = weight
        return scores
    if method!='shap': raise ValueError(method)
    import shap
    state = np.random.get_state()
    try:
        np.random.seed(42)
        kernel = shap.KernelExplainer(lambda masks: mask_predict(masks)[:,target],np.zeros((1,count)))
        return np.asarray(kernel.shap_values(np.ones((1,count)),nsamples=budget-2,
            l1_reg=f'num_features({min(10,count)})',silent=True)).reshape(-1)
    finally:
        np.random.set_state(state)
