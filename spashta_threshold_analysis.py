import os
import time
import csv
import random
import json
import hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib.pyplot as plt
import torch
import librosa
import joblib
from se_resnet_model import SEResNet_BiGRU_Attention
from se_resnet_features import extract_spectrogram_features

# ════════════════════════════════════════════════════════════
#  Setup & Constants
# ════════════════════════════════════════════════════════════
DATASET_DIR = "hindi_dataset"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "se_resnet_best_model.pt"
ENCODER_PATH = "se_resnet_label_encoder.pkl"
SCALER_PATH = "se_resnet_scaler.pkl"

class SpectrogramScaler:
    def __init__(self):
        self.means = None
        self.stds  = None
    def fit(self, X):
        self.means = X.mean(axis=(0, 2, 3))
        self.stds  = X.std(axis=(0, 2, 3))
        self.stds[self.stds < 1e-8] = 1.0
        return self
    def transform(self, X):
        if X.ndim == 3:
            return ((X - self.means[:, None, None]) / self.stds[:, None, None]).astype(np.float32)
        return ((X - self.means[None, :, None, None]) / self.stds[None, :, None, None]).astype(np.float32)
    def fit_transform(self, X):
        return self.fit(X).transform(X)

# ════════════════════════════════════════════════════════════
#  Masking Helpers
# ════════════════════════════════════════════════════════════
def reconstruct_audio(y, importance, sr=16000, threshold_ratio=0.6):
    if len(importance) == 0:
        return y.copy()
    max_imp = np.max(importance)
    if max_imp <= 0:
        return y.copy()
    thresh = threshold_ratio * max_imp
    mask_steps = (importance >= thresh).astype(float)
    stride = len(y) // len(importance) if len(importance) > 0 else int(0.1 * sr)
    if stride <= 0:
        stride = 1
    mask = np.zeros_like(y)
    for i, val in enumerate(mask_steps):
        s = i * stride
        e = min(s + stride, len(mask))
        mask[s:e] = val
    mask = np.convolve(mask, np.ones(1000) / 1000, mode="same")
    return y * mask

def reconstruct_audio_inverse(y, importance, sr=16000, threshold_ratio=0.6):
    if len(importance) == 0:
        return np.zeros_like(y)
    max_imp = np.max(importance)
    if max_imp <= 0:
        return np.zeros_like(y)
    thresh = threshold_ratio * max_imp
    mask_steps = (importance < thresh).astype(float)
    stride = len(y) // len(importance) if len(importance) > 0 else int(0.1 * sr)
    if stride <= 0:
        stride = 1
    mask = np.zeros_like(y)
    for i, val in enumerate(mask_steps):
        s = i * stride
        e = min(s + stride, len(mask))
        mask[s:e] = val
    mask = np.convolve(mask, np.ones(1000) / 1000, mode="same")
    return y * mask

# ════════════════════════════════════════════════════════════
#  Model Inference and Explanation Generation
# ════════════════════════════════════════════════════════════
def predict_raw(y, sr, model, scaler):
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    feat = extract_spectrogram_features(y, sr)
    feat_sc = scaler.transform(feat)
    x = torch.tensor(feat_sc[np.newaxis], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
            logits, _ = model(x)
            prob = torch.softmax(logits[0], dim=0).cpu().numpy()
    return prob

def compute_fixed_importance(y, sr, model, scaler, pred_idx, prob_orig,
                             window_sec=0.5, stride_sec=0.1, inference_batch_size=4):
    """Run the existing SPASHTA perturbation once, independently of threshold."""
    full_spec = extract_spectrogram_features(y, sr)
    stride = int(stride_sec * sr)
    win = int(window_sec * sr)
    hop_length = 128
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    features_batch = []
    for start in range(0, len(y), stride):
        end = min(start + win, len(y))
        masked = full_spec.copy()
        masked[:, :, start // hop_length:end // hop_length] = 0.0
        features_batch.append(scaler.transform(masked))
    # Eval-mode predictions are independent across recordings/windows. Small
    # batches avoid holding all SE-ResNet intermediate activations in memory.
    probabilities = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
        for offset in range(0, len(features_batch), inference_batch_size):
            x = torch.tensor(np.array(features_batch[offset:offset + inference_batch_size]),
                             dtype=torch.float32).to(DEVICE)
            logits, _ = model(x)
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(probabilities)
    runtime = time.perf_counter() - started
    return prob_orig[pred_idx] - probabilities[:, pred_idx], runtime


def selection_steps(importance, threshold_ratio):
    """Describe the existing reconstruction rule, including its fallback."""
    if not 0 <= threshold_ratio <= 1:
        raise ValueError("Threshold ratio must be between zero and one.")
    # Existing reconstruction returns all audio when no score is positive.
    if len(importance) == 0 or np.max(importance) <= 0:
        return np.ones_like(importance, dtype=bool)
    return importance >= threshold_ratio * np.max(importance)


def run_analysis(num_samples=16, window_sec=0.5, stride_sec=0.1):
    if window_sec <= 0 or stride_sec <= 0:
        raise ValueError("Window and stride must be positive.")
    os.makedirs("results", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    # Load assets
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Trained SE-ResNet model assets are missing! Please train the model first.")

    encoder = joblib.load(ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)
    model = SEResNet_BiGRU_Attention(num_classes=len(encoder.classes_), gru_hidden=128, dropout=0.5)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    model.to(DEVICE)

    # Sample files from dataset
    valid_emotions = set(encoder.classes_)
    class_to_files = {emo: [] for emo in valid_emotions}
    for root, _, files in os.walk(DATASET_DIR):
        dir_name = os.path.basename(root).lower()
        if dir_name in valid_emotions:
            for f in files:
                if f.lower().endswith(".wav"):
                    class_to_files[dir_name].append(os.path.join(root, f))

    sampled_files = []
    files_per_class = max(1, num_samples // len(valid_emotions))
    random.seed(42)
    for emo in sorted(class_to_files.keys()):
        files = class_to_files[emo]
        if files:
            sampled_files.extend(random.sample(files, min(len(files), files_per_class)))

    # Fallback to general files if needed
    if len(sampled_files) < num_samples:
        all_wavs = []
        for emo, files in class_to_files.items():
            all_wavs.extend(files)
        sampled_files.extend(random.sample(all_wavs, min(len(all_wavs), num_samples - len(sampled_files))))

    print(f"[INFO] Running systematic threshold analysis on {len(sampled_files)} files...")

    thresholds = [0.2, 0.4, 0.5, 0.6, 0.8]
    
    # Store aggregated results per threshold
    results_by_thresh = {t: {"gain": [], "drop": [], "runtime": [], "selected_frames": [], "pct_retained": []} for t in thresholds}

    per_sample = []
    attribution_maps = {}
    # Evaluate each file
    for idx, fpath in enumerate(sampled_files):
        print(f"  [{idx+1}/{len(sampled_files)}] Processing {os.path.basename(fpath)}...")
        try:
            y, sr = librosa.load(fpath, sr=16000)
            DURATION = 4
            target_len_samples = sr * DURATION
            if len(y) < target_len_samples:
                y = np.pad(y, (0, target_len_samples - len(y)))
            else:
                y = y[:target_len_samples]
            
            # Normalise
            max_val = np.max(np.abs(y))
            if max_val > 0:
                y = y / max_val

            # Baseline Prediction
            prob_orig = predict_raw(y, sr, model, scaler)
            pred_idx = np.argmax(prob_orig)
            print("    Baseline ready; computing fixed attribution map...", flush=True)

            importance, runtime = compute_fixed_importance(
                y, sr, model, scaler, pred_idx, prob_orig, window_sec, stride_sec
            )
            attribution_maps[f"sample_{idx:02d}"] = importance
            print("    Fixed map ready; evaluating five thresholds...", flush=True)
            prob_empty = predict_raw(np.zeros_like(y), sr, model, scaler)
            previous_selection = np.ones_like(importance, dtype=bool)
            sample_rows = []
            # Apply every threshold to exactly the same importance map.
            for t in thresholds:
                selected_steps = selection_steps(importance, t)
                if np.any(selected_steps & ~previous_selection):
                    raise AssertionError("Increasing threshold added selected regions.")
                previous_selection = selected_steps
                n_selected = int(np.sum(selected_steps))
                pct_retained = n_selected / len(importance) * 100

                # Compute Drop (Delete Saliency)
                y_delete = reconstruct_audio_inverse(y, importance, sr, threshold_ratio=t)
                prob_delete = predict_raw(y_delete, sr, model, scaler)
                drop = prob_orig[pred_idx] - prob_delete[pred_idx]

                # Compute Gain (Keep Saliency)
                y_retain = reconstruct_audio(y, importance, sr, threshold_ratio=t)
                prob_retain = predict_raw(y_retain, sr, model, scaler)
                
                gain = prob_retain[pred_idx] - prob_empty[pred_idx]

                sample_rows.append({
                    "sample_id": f"sample_{idx:02d}", "file": fpath,
                    "threshold": t, "predicted_class": str(encoder.classes_[pred_idx]),
                    "original_probability": float(prob_orig[pred_idx]),
                    "empty_probability": float(prob_empty[pred_idx]),
                    "retained_probability": float(prob_retain[pred_idx]),
                    "deleted_probability": float(prob_delete[pred_idx]),
                    "gain": float(gain), "drop": float(drop),
                    "attribution_runtime_s": runtime,
                    "window_count": len(importance), "selected_bins": n_selected,
                    "retained_bins_pct": pct_retained,
                    "no_positive_importance": bool(np.max(importance) <= 0),
                })
            # Commit a recording only after every threshold succeeds.
            per_sample.extend(sample_rows)
            for row in sample_rows:
                values = results_by_thresh[row["threshold"]]
                for key, source in [("gain", "gain"), ("drop", "drop"),
                                    ("runtime", "attribution_runtime_s"),
                                    ("selected_frames", "selected_bins"),
                                    ("pct_retained", "retained_bins_pct")]:
                    values[key].append(row[source])
        except Exception as e:
            raise RuntimeError(f"Threshold analysis failed for {fpath}; results not replaced.") from e

    # Compute Averages
    final_summary = []
    for t in thresholds:
        summary = {
            "threshold": t,
            "avg_gain": np.mean(results_by_thresh[t]["gain"]),
            "avg_drop": np.mean(results_by_thresh[t]["drop"]),
            "avg_runtime": np.mean(results_by_thresh[t]["runtime"]),
            "avg_frames": np.mean(results_by_thresh[t]["selected_frames"]),
            "avg_retained": np.mean(results_by_thresh[t]["pct_retained"])
        }
        final_summary.append(summary)

    if not per_sample:
        raise RuntimeError("No recordings were evaluated.")
    if any(final_summary[i + 1]["avg_retained"] > final_summary[i]["avg_retained"] + 1e-9
           for i in range(len(final_summary) - 1)):
        raise AssertionError("Mean retention must be non-increasing.")
    with open("results/threshold_per_sample.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_sample[0]))
        writer.writeheader()
        writer.writerows(per_sample)
    np.savez_compressed("results/threshold_attributions.npz", **attribution_maps)
    metadata = {
        "created_at": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
        "model": "SE-ResNet-BiGRU-Attention", "device": str(DEVICE),
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "seed": 42, "window_sec": window_sec, "stride_sec": stride_sec,
        "perturbation_inference_batch_size": 4,
        "duration_sec": 4, "sample_rate": 16000, "thresholds": thresholds,
        "recordings": len(sampled_files), "sampled_files": sampled_files,
        "selection_rule": "importance >= threshold_ratio * max(importance)",
        "nonpositive_fallback": "retain all audio, delete all audio (existing reconstruction behavior)",
        "gain_definition": "P(retained) - P(empty)",
        "drop_definition": "P(original) - P(deleted)",
        "retention_definition": "selected 0.1-second bins / all bins, before smoothing, including padding",
        "runtime_definition": "shared attribution time: masking, scaling, transfer, batched inference; excludes feature extraction and reconstruction",
        "sampling": "existing seed-42 class-balanced sample from complete dataset; not a held-out evaluation",
        "hashes": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                   for name in [__file__, MODEL_PATH, SCALER_PATH, ENCODER_PATH]},
        "audio_hashes": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                         for name in sampled_files},
    }
    Path("results/threshold_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Save to CSV
    csv_path = "results/threshold_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Threshold", "Average Gain", "Average Drop", "Average Runtime (s)", "Selected Frames", "Audio Retained (%)"])
        for s in final_summary:
            writer.writerow([s["threshold"], s["avg_gain"], s["avg_drop"], s["avg_runtime"], s["avg_frames"], s["avg_retained"]])
    print(f"\n[OK] Saved results to '{csv_path}'.")

    # Generate Line Plots
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    t_vals = [s["threshold"] for s in final_summary]
    
    # 1. Threshold vs Gain
    plt.figure(figsize=(6, 4))
    plt.plot(t_vals, [s["avg_gain"] for s in final_summary], marker='o', color='forestgreen', lw=2)
    plt.title("Threshold Ratio vs Average Gain")
    plt.xlabel("Threshold Ratio")
    plt.ylabel("Average Gain")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("plots/threshold_vs_gain.png", dpi=150)
    plt.close()

    # 2. Threshold vs Drop
    plt.figure(figsize=(6, 4))
    plt.plot(t_vals, [s["avg_drop"] for s in final_summary], marker='s', color='crimson', lw=2)
    plt.title("Threshold Ratio vs Average Drop")
    plt.xlabel("Threshold Ratio")
    plt.ylabel("Average Drop")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("plots/threshold_vs_drop.png", dpi=150)
    plt.close()

    # 3. Threshold vs Runtime
    plt.figure(figsize=(6, 4))
    plt.plot(t_vals, [s["avg_runtime"] for s in final_summary], marker='^', color='royalblue', lw=2)
    plt.title("Shared Fixed-Window Attribution Runtime")
    plt.xlabel("Threshold Ratio")
    plt.ylabel("Runtime (seconds)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("plots/threshold_vs_runtime.png", dpi=150)
    plt.close()
    
    print("[OK] Generated line plots in plots/: 'threshold_vs_gain.png', 'threshold_vs_drop.png', 'threshold_vs_runtime.png'.")

    plt.figure(figsize=(6, 4))
    plt.plot(t_vals, [s["avg_retained"] for s in final_summary], marker="o", color="teal")
    plt.xlabel("Threshold ratio")
    plt.ylabel("Selected temporal bins (%)")
    plt.title("Threshold Sensitivity with Fixed 0.5-second Window")
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/threshold_vs_retention.png", dpi=150)
    plt.close()

    # Output experiment table
    print("\n" + "=" * 80)
    print("  SPASHTA Fixed-Window Threshold Sensitivity Analysis — Paper-Ready Table")
    print("=" * 80)
    print("| Threshold | Average Gain | Average Drop | Runtime (s) | Selected Frames | Audio Retained (%) |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in final_summary:
        t = s["threshold"]
        g = f"{s['avg_gain']:.4f}"
        d = f"{s['avg_drop']:.4f}"
        r = f"{s['avg_runtime']:.4f}"
        f_cnt = f"{s['avg_frames']:.2f}"
        ret = f"{s['avg_retained']:.2f}%"
        print(f"| {t:.1f} | {g} | {d} | {r} | {f_cnt} | {ret} |")
    print("=" * 80 + "\n")

    return final_summary

if __name__ == "__main__":
    run_analysis()
