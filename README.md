<div align="center">

![Handwritten Character & Word Recognition Banner](docs/banner.svg)

<p>
  <a href="https://handwritten-recognition.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit Demo"/></a>
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.16%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow / Keras"/>
  <img src="https://img.shields.io/badge/OpenCV-Headless-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/NumPy-Scientific-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/scikit--learn-Metrics-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/pytest-Test%20Suite-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest"/>
</p>

<p>
  <a href="https://handwritten-recognition.streamlit.app/"><strong>Launch Interactive Demo ↗</strong></a> •
  <a href="#dual-pipeline-architecture">Architecture</a> •
  <a href="#benchmarks--evaluation">Benchmarks</a> •
  <a href="#scientific-caveats--scope">Caveats</a> •
  <a href="#quick-start--commands">Quick Start</a>
</p>

</div>

---

## Overview

**Handwritten Character & Word Recognition** is a dual deep-learning OCR system and interactive **Streamlit** application supporting both **single-character classification** and **isolated handwritten word transcription**:

1. **Character Recognition (`CharNet` CNN · EMNIST Balanced):** A lightweight custom VGG-style Convolutional Neural Network trained on the **EMNIST Balanced** dataset (**47 classes**: digits, uppercase, and lowercase letters), achieving **90.32% test accuracy** across **18,800 held-out test images**.
2. **Word Recognition (`IAM CRNN` · CNN + BiLSTM + CTC):** A sequence-to-sequence Convolutional Recurrent Neural Network (`(batch, 128, 32, 1)` input → 80-class logits over 32 time steps → greedy CTC decoding) evaluated on the **IAM Handwriting Dataset** (**115,320 word images**, **96,454 usable** valid crops), scoring **72.3% exact word match / 11.0% CER** on the 1,000-word benchmark and **73.6% exact match** across 9,508 test-split words.

Try both pipelines interactively on the live web app: **[handwritten-recognition.streamlit.app](https://handwritten-recognition.streamlit.app/)**.

---

## Dual-Pipeline Architecture

```mermaid
flowchart LR
    Input["Canvas Drawing or<br/>Uploaded Image"] --> UI["Streamlit Web App<br/>app.py"]

    UI -->|"Single Character Mode"| PrepC["Grayscale · Polarity<br/>Resize 28×28×1 · Normalize"]
    PrepC --> CharNet["CharNet CNN<br/>Conv + BatchNorm + GAP<br/>47-Class Softmax"]
    CharNet --> OutC["Top-3 Characters<br/>+ Confidence %"]

    UI -->|"Word Mode (Primary)"| PrepW["Polarity Normalize · Crop Margins<br/>Aspect-Preserving Pad<br/>128×32×1 Tensor"]
    PrepW --> CRNN["IAM CRNN<br/>CNN Feature Extractor<br/>+ Bidirectional LSTM<br/>80 Classes × 32 Steps"]
    CRNN --> CTC["Greedy CTC Decoder<br/>Collapse Repeats · Strip Blanks"]
    CTC --> OutW["Predicted Word"]

    UI -.->|"Optional Diagnostic Fallback"| Seg["src/segmentation.py<br/>Connected Components<br/>+ Line Removal"]
    Seg -.->|"Per-Crop Classification"| CharNet
```

### Key Modeling Decisions
- **Single Character (`CharNet`):** 28×28 grayscale inputs processed by stacked convolution blocks with Batch Normalization, Dropout, and Global Average Pooling trained with categorical cross-entropy on the EMNIST Balanced training split (90/10 stratified train/validation split while leaving the official 18,800-image test split untouched).
- **Handwritten Words (`IAM CRNN`):** Processes the full word holistically without brittle character cutting. Emits 80-token probability distributions across 32 horizontal time steps, decoded via greedy Connectionist Temporal Classification (CTC) collapse.
- **Diagnostic Fallback (`src/segmentation.py`):** Heuristic connected-component segmentation with notebook ruling-line removal remains available strictly for debugging; because it classifies isolated crops with `CharNet`, it is expected to struggle on cursive or touching letters and is not a substitute for sequence-level CRNN inference.

---

## Benchmarks & Evaluation

| Pipeline | Dataset | Evaluation Split | Headline Metrics | Saved Report |
|---|---|---|---|---|
| **CharNet CNN** (Single Character) | **EMNIST Balanced** (47 classes · 112,800 train / 18,800 test) | Official held-out test set (**18,800** characters) | **90.32% Accuracy** · `0.2748` Test Loss · `0.9023` Macro F1 | [`results/evaluation_report.json`](results/evaluation_report.json) |
| **IAM CRNN + CTC** (Word Benchmark) | **IAM Handwriting** (115,320 images · 96,454 usable `ok` crops) | 1,000-word benchmark sample (67 test writers, `seed=42`) | **72.30% Exact Match** · **11.04% CER** · `27.77%` WER · `~3.3 ms/word` | [`results/iam_crnn_evaluation_report.json`](results/iam_crnn_evaluation_report.json) |
| **IAM CRNN + CTC** (Full Test Split) | **IAM Handwriting** | All **9,508** test-split words | **73.55%–73.61% Exact Match** (preprocessing comparison) | [`results/iam_crnn_preprocessing_comparison.json`](results/iam_crnn_preprocessing_comparison.json) |

---

## Scientific Caveats & Scope

> [!WARNING]
> **Unverified Writer-Disjointness of Saved CRNN Checkpoint:** Although the local evaluation script constructs a deterministic writer-disjoint split (`seed=42`, 67 held-out test writers with zero writer/form/image overlap), the original training provenance of the saved checkpoint `models/iam_crnn_best.keras` has **not** been verified against primary training logs. Consequently, **72.3% exact match / 11.0% CER** (and **73.6%** on 9,508 words) must be interpreted as an evaluation benchmark rather than proven unseen-writer generalization.

> [!NOTE]
> **Real-World Validation Pending:** The `data/real_world_validation/` directory currently contains **0 labeled samples**. Real-world accuracy on arbitrary phone photos, varied lighting, or out-of-distribution user handwriting has not yet been benchmarked quantitatively.

- **Scope Boundary:** Supports single characters and isolated single words only — it does not perform full-page layout analysis or multi-line sentence transcription.

---

## Project Structure

```text
Handwritten_Character_Recognition-main/
├── app.py                   # Interactive Streamlit web app (canvas draw + file upload)
├── run_pipeline.py          # Unified CLI for CharNet training/eval and IAM CRNN evaluation
├── requirements.txt         # Python dependencies
├── src/
│   ├── config.py            # Paths, hyperparameters, and dataset constants
│   ├── data_loader.py       # EMNIST IDX & IAM dataset loaders
│   ├── preprocessing.py     # Polarity normalization, cropping, resizing, CRNN tensor builder
│   ├── model.py             # CharNet CNN and CRNN architecture builders
│   ├── train.py             # Training loops & callbacks
│   ├── evaluate.py          # Accuracy, CER, WER, and report generation
│   ├── inference.py         # Character & CRNN CTC inference helpers
│   └── segmentation.py      # Optional heuristic connected-component diagnostic fallback
├── models/                  # Saved compiled .keras checkpoints (including iam_crnn_best.keras)
├── notebooks/               # Exploratory data analysis and training notebooks
├── results/                 # JSON evaluation reports, confusion matrix, error analysis plots
├── docs/                    # Hero banner (banner.svg)
└── tests/                   # Pytest unit, CRNN, preprocessing, segmentation & regression tests
```

---

## Quick Start & Commands

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web App

```bash
streamlit run app.py
```

### 3. Run Tests

```bash
# Dataset-independent regression tests (runs without raw EMNIST/IAM files)
pytest tests/test_repair_regressions.py -v

# Full test suite (requires local EMNIST IDX files + TensorFlow checkpoints)
pytest tests/ -v
```

### 4. Training & Evaluation CLI (`run_pipeline.py`)

Raw EMNIST and IAM datasets are excluded from Git via `.gitignore`. Place local copies under `data/raw/EMNIST/` and `data/IAM/` before running dataset evaluations:

```bash
# Train CharNet and evaluate best checkpoint on the held-out EMNIST test split
python run_pipeline.py

# Evaluate saved CharNet checkpoint without retraining
python run_pipeline.py --eval-only

# Evaluate saved IAM CRNN on the 1,000-word benchmark sample
python run_pipeline.py --eval-crnn --skip-charnet --crnn-samples 1000

# Evaluate both models in one command
python run_pipeline.py --eval-only --eval-crnn
```
