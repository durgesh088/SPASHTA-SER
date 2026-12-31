# SPASHTA: Speech Posthoc Attribution with Salient Highlighting for Transparent Analysis

This repository contains the implementation and reproducible experimental suite for **SPASHTA**, a model-agnostic, post-hoc explainability framework for Speech Emotion Recognition (SER). SPASHTA estimates frame-wise acoustic attribution by measuring prediction confidence degradation under deterministic sliding-window temporal perturbations (0.5 s window, 0.1 s stride) and reconstructs the most salient speech segments into a listenable waveform ($y_{\text{salient}}$) for human inspection.

SPASHTA is evaluated across four SER architectures—**CNN-BiGRU-Attention**, **Hybrid 1D-CNN-BiLSTM**, **SE-ResNet-BiGRU-Attention**, and speaker-disjoint fine-tuned **IndicWav2Vec-Hindi**—and benchmarked against **1D RISE**, **temporal KernelSHAP**, **GradientSHAP**, and **LIME**.

---

## Repository Structure

```
├── app.py                            # Interactive Streamlit Web Application
│
├── original_model.py                 # CNN-BiGRU-Attention architecture (374-D pooled features)
├── original_utils.py                 # Acoustic feature extraction (MFCC, Mel, Chroma, Pitch, Energy)
├── original_train.py                 # Training script for CNN-BiGRU-Attention
│
├── cnn_lstm_model.py                 # Hybrid 1D-CNN-BiLSTM architecture
├── cnn_lstm_features.py              # Sequential feature extraction (161 x 125)
├── cnn_lstm_preprocess.py            # Speech enhancement pipeline (Kalman -> NLMS -> Wiener filter)
├── cnn_lstm_train.py                 # Training script for Hybrid 1D-CNN-BiLSTM
│
├── se_resnet_model.py                # SE-ResNet-BiGRU-Attention architecture
├── se_resnet_features.py             # 3-channel spectrogram feature extraction (3 x 64 x 501)
├── se_resnet_train.py                # Training script for SE-ResNet-BiGRU-Attention
│
├── pretrained_experiments/           # Speaker-disjoint Hindi SER audit & IndicWav2Vec-Hindi runner
│   ├── core.py                       # CPU model adapter & waveform explainers (SPASHTA, RISE, LIME, SHAP)
│   ├── run.py                        # Evaluation & inference runner for IndicWav2Vec-Hindi
│   ├── dataset_audit.json            # Audited 3,199-clip Hindi SER corpus & Actors 1-6 / 7 / 8 split
│   ├── manifest.csv                  # Per-file SHA-256 hashes, actor/session labels, and partitions
│   └── SETUP.txt                     # Setup guide for pretrained checkpoints
│
├── compare_xai.py                    # Matched-budget XAI benchmark (SPASHTA vs. RISE vs. KernelSHAP vs. LIME)
├── comparison_baselines.py           # Black-box temporal LIME, KernelSHAP, and 1D RISE adapters
├── run_xai_benchmark.py              # Unified 4-model waveform XAI benchmark (SPASHTA, RISE, LIME, SHAP)
├── spashta_robustness.py             # Acoustic-perturbation robustness runner (noise, volume, time shift)
├── robustness_baselines.py           # LIME & GradientSHAP adapters for robustness evaluation
├── run_model_thresholds.py           # 4-model fixed-map threshold sweep (tau in {0.2, 0.4, 0.6, 0.8})
├── spashta_threshold_analysis.py     # SE-ResNet fixed-window threshold diagnostic
├── validate_spashta_models.py        # Cross-architecture model validation suite
├── generate_results_report.py        # Combined post-CODS experimental results PDF generator
├── generate_threshold_report.py      # Standalone threshold diagnostic PDF generator
│
├── tests/                            # Automated unit tests
│   ├── test_rise_explainer.py        # Unit tests for 1D temporal RISE (feature & waveform)
│   ├── test_pretrained_experiments.py# Unit tests for occlusion, retention masks & reconstruction
│   └── test_threshold_analysis.py    # Unit tests for fixed-map monotonic threshold behavior
│
├── requirements_sparsha.txt          # Python package dependencies
├── LICENSE                           # Apache 2.0 License
└── README.md                         # Project documentation
```

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/durgesh088/SPASHTA-SER.git
cd SPASHTA-SER
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements_sparsha.txt
```

For the pretrained **IndicWav2Vec-Hindi** experiments, install the additional dependencies in `pretrained_experiments/requirements.txt` (see `pretrained_experiments/SETUP.txt`).

---

## Pre-trained Checkpoints & Dataset Download

Due to file size constraints, trained model weights (`.pt` / `.safetensors`), scalers (`.pkl`), label encoders (`.pkl`), and audio dataset files are hosted externally:

**[Download Model Checkpoints, Scalers & Dataset (Google Drive)](https://drive.google.com/drive/folders/1l7BRMD9U4baM0aQhWN5xCYxQTFVqhwW8)**

### Required Files:
* **Feature-based Checkpoints (place in repo root):** `original_best_model.pt`, `cnn_lstm_best_model.pt`, `se_resnet_best_model.pt`
* **Scalers & Encoders (place in repo root):** `original_scaler.pkl`, `original_label_encoder.pkl`, `cnn_lstm_scaler.pkl`, `cnn_lstm_label_encoder.pkl`, `se_resnet_scaler.pkl`, `se_resnet_label_encoder.pkl`
* **Pretrained IndicWav2Vec-Hindi Checkpoint:** place under `models/indicwav2vec_weighted_control_seed42/` (see `pretrained_experiments/SETUP.txt`)
* **Dataset Directory:** `hindi_dataset/` (audited speaker-disjoint partition documented in `pretrained_experiments/dataset_audit.json` and `pretrained_experiments/manifest.csv`)

---

## Usage

### Running the Interactive Streamlit Web App

```bash
python -m streamlit run app.py
```

Available modes:
1. **Upload File:** Upload `.wav` speech samples for emotion prediction, spectrogram/attribution plots, and listenable SPASHTA audio reconstruction.
2. **Record Audio:** Capture live speech via microphone for real-time prediction and saliency analysis.
3. **Run Test Dataset:** Batch evaluate samples from `hindi_dataset/` with confusion matrices and runtime statistics.

---

### Reproducing Experiments & Benchmarks

```bash
# 1. Matched-Budget XAI Benchmark (SPASHTA vs. 1D RISE vs. KernelSHAP vs. LIME)
#    20 matched recordings, 100 model queries/clip, 20% audio retention, isolated processes
python compare_xai.py --method all --samples 20 --budget 100 --fraction 0.2

# 2. Acoustic-Perturbation Robustness Analysis (volume +/-3 dB, time shifts +/-100 ms, noise)
python spashta_robustness.py --method spashta --samples 20 --repeats 3
python spashta_robustness.py --method lime --samples 20 --repeats 3
python spashta_robustness.py --method shap --samples 20 --repeats 3

# 3. Four-Model Fixed-Map Threshold Sensitivity Sweep (window=0.5s, stride=0.1s)
python run_model_thresholds.py --model bigru
python run_model_thresholds.py --model cnn_lstm
python run_model_thresholds.py --model se_resnet
python run_model_thresholds.py --model indic

# 4. Unified Four-Model Waveform XAI Benchmark (SPASHTA, RISE, LIME, KernelSHAP)
python run_xai_benchmark.py --model all --method all --budget 100 --limit 16

# 5. SE-ResNet Fixed-Window Threshold Diagnostic & Combined PDF Report
python spashta_threshold_analysis.py
python generate_results_report.py
```

### Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## License

This project is licensed under the **Apache 2.0 License**. See the [LICENSE](LICENSE) file for details.
