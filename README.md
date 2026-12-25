# 🚆 RailForecast

<div align="center">
  <h3>Unreserved Railway Demand & Traffic Analytics with Transfer Learning and Interactive Dashboard</h3>
</div>

<div align="center">
  <a href="https://railforecast-unreserved-railway-demand-traffic-analytics-zphsx.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Live Demo"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white" alt="TensorFlow"></a>
  <a href="https://keras.io/"><img src="https://img.shields.io/badge/Keras-API-red?logo=keras&logoColor=white" alt="Keras"></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="https://pdm-project.org/"><img src="https://img.shields.io/badge/PDM-Packages-6C47FF" alt="PDM"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
</div>

<div align="center">
  <img src="https://img.shields.io/badge/Test%20Macro%20F1-0.3420-brightgreen" alt="Best test macro F1 (v4)">
  <img src="https://img.shields.io/badge/Test%20Accuracy-35.66%25-blue" alt="Best test accuracy (v4)">
  <img src="https://img.shields.io/badge/Models-v4%20%26%20v5%20Artifacts-purple" alt="v4 and v5 models">
  <img src="https://img.shields.io/badge/Classes-3%20(Low%20%7C%20Med%20%7C%20High)-8B5CF6" alt="3 demand classes">
  <img src="https://img.shields.io/badge/Dataset-134%2C320%20Rows-20BEFF" alt="134,320 aggregated rows">
</div>

<div align="center">
  <h3>Forecasting crowded tracks before the train pulls in.</h3>
  <p>Analyze · Forecast · Navigate</p>
</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Detailed Per-Class Performance](#-detailed-per-class-performance)
- [Error Analysis](#-error-analysis)
- [Comprehensive Model Comparison](#-comprehensive-model-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**RailForecast** is a machine learning and deep learning analytics application built to forecast unreserved railway passenger demand levels (*Low*, *Medium*, and *High*) at the route level. Unlike reserved train seating, unreserved railway demand is highly volatile and noisy—making strict leakage prevention, class-imbalance handling, and calibrated decision thresholds essential.

The repository includes the **`v4` baseline pipeline** (**12 trained model configurations** across **Random Forest**, **HistGradientBoosting**, **Feedforward Neural Network (FNN)**, and **Transfer Learning FNN (FNN-TL)** with a **Denoising Autoencoder**) alongside **`v5` scripts, ordinal/classifier model artifacts (`models/v5/`), and diagnostic plots (`assets/v5/`)**, paired with a **ToQger-themed Streamlit dashboard** deployed on Streamlit Community Cloud.

### 🎓 Academic Context

- **Developer:** Fathih Imola Satria
- **Student ID:** 202510370110319
- **Course:** Machine Learning (Pembelajaran Mesin)
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Practical Examination (UAP)
- **Theme:** Transportation & Railway Traffic Analytics
- **Data Type:** Tabular

### 🌟 Project Highlights

- **134,320 aggregated rows** built from the Kaggle Indian Railway (UTS 2025) unreserved booking dataset, engineered into **71 input features** (`v4`) from **13 source/dashboard columns**.
- Route-stratified **64% / 16% / 20%** Train / Validation / Test split with **strict train-only historical profiling** and tertile thresholds to prevent data leakage.
- **12 `v4` model runs** spanning classical ensembles and neural networks: Random Forest, HistGradientBoosting, FNN, and FNN-TL.
- Confirmed `v4` best selected model (**FNN-TL with Denoising Autoencoder + SMOTE + Jitter 2x + Macro F1 calibration**) achieving **35.66% Test Accuracy** and **0.3420 Test Macro F1**—up **+2.16 percentage points** in accuracy and **+0.0115** in Macro F1 over `v3`.
- Extended **`v5` pipeline & artifacts** (`train_v5.py`, `models/v5/`, `assets/v5/`) covering ordinal neural/boosting regressors (`fnn_ordinal_*`, `fnn_tl_ordinal_v5`, `hgbr_ordinal_*`) and classifiers (`rf_clf_v5`, `hgb_clf_v5*`).
- Reproducible environment via **PDM** (`pyproject.toml`, `pdm.lock`) and `requirements.txt`, artifact verification (`check_artifacts.py`), sklearn rebuild utility (`rebuild_sklearn.py`), and live **Streamlit** dashboard (`app.py`).

> RailForecast is an academic prototype for tabular demand-level classification on historical unreserved booking records, not a real-time railway ticketing or crowd-control system.

---

## 📊 Dataset

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset | Indian Railway Unreserved Ticket Booking (UTS 2025) |
| Source | Kaggle |
| Aggregated Records | 134,320 rows |
| Source / Dashboard Input Columns | 13 columns |
| Engineered Input Features (`v4`) | 71 features (calendar, route, and train-only historical profiles) |
| Prediction Granularity | Route-level demand |
| Target Classes | 3 (`Low`, `Medium`, `High`) |
| Labeling Strategy | Train-only tertile thresholds |
| Split Strategy | Route-stratified split (64% / 16% / 20%) |

The three target demand categories represent relative passenger demand tiers:

- **`Low`** — lower tertile passenger demand
- **`Medium`** — middle tertile passenger demand
- **`High`** — upper tertile passenger demand

### Data Split Distribution

| Split | Share | Rows | Purpose |
|---|---:|---:|---|
| Training | 64.00% | 85,964 | Historical profiling, augmentation, model fitting, and calibration |
| Validation | 16.00% | 21,492 | Model selection and hyperparameter/checkpoint monitoring |
| Testing | 20.00% | 26,864 | Final held-out performance evaluation |
| **Total** | **100.00%** | **134,320** | Complete aggregated dataset |

### 📈 Data Distribution Visualization

```text
Training     64.00%  ██████████████████████████                85,964
Validation   16.00%  ██████                                    21,492
Testing      20.00%  ████████                                  26,864
```

### ⚖️ Imbalance & Leakage Strategy

To keep evaluation realistic and prevent target leakage:

- **Train-only tertile thresholds** define `Low`, `Medium`, and `High` strictly from training distribution statistics.
- **Train-only historical route profiles** are computed exclusively from the training partition before being mapped to validation and test sets.
- **Training-only augmentation** (**SMOTE + Jitter 2x**) addresses class imbalance and boosts representation without touching validation or test data.

### 🗺️ Route Sparsity & Demand Share

![Route Sparsity and Share](assets/route_sparsity_and_share.png)

---

## ⚙️ Data Preprocessing

All 12 `v4` model configurations share the same route-stratified split and anti-leakage feature pipeline so comparisons remain fair and reproducible.

```text
Indian Railway UTS 2025 Dataset (Kaggle)
    ↓
Aggregation (134,320 rows · 13 core input columns)
    ↓
Route-Stratified Split (64% Train / 16% Val / 20% Test)
    ↓
Train-Only Tertile Labeling (Low / Medium / High)
    ↓
Feature Engineering (71 features: calendar + route + train-only history)
    ↓
Training-Only Augmentation (SMOTE + Jitter 2x)
    ↓
Model Training (12 v4 runs across 4 architectures · v5 ordinal/clf extensions)
    ↓
Train-Only Macro F1 Calibration
    ↓
Held-out Testing & Artifact Export (models/ · models/v5/ · data/ · assets/)
```

### Pipeline Configuration (`v4`)

| Stage | Configuration | Applied To |
|---|---|---|
| Feature Set | 71 features derived from 13 core columns (calendar, route, historical stats) | Train / Val / Test (history fit on Train only) |
| Target Definition | 3 demand classes via tertile cutoffs | Fit on Train only |
| Resampling / Augmentation | SMOTE + Jitter (2x) | Training set only |
| Threshold / Probability Calibration | Macro F1 optimization | Fit on Train only |

**Methodological note:** Because historical features, tertile boundaries, augmentation, and Macro F1 calibration are strictly fitted on the training partition, reported test scores reflect genuine out-of-sample generalization on noisy unreserved demand data.

---

## 🏗️ Models Architecture

Twelve `v4` model runs are trained and evaluated across four complementary architectures, complemented by `v5` ordinal and classifier variants inside `models/v5/`.

### 1️⃣ Random Forest (RF)

An ensemble bagging classifier that builds multiple decision trees on randomized subsets of data and features to capture non-linear route and calendar interactions without requiring gradient optimization.

- **Role:** Classical tree-based ensemble baseline.
- **Artifact Format:** Serialized `.pkl` model inside `models/` (`rf_Baseline.pkl`, `rf_SMOTE.pkl`, `rf_SMOTE_Jitter.pkl`) and `models/v5/rf_clf_v5.pkl`.
- **Key Characteristic:** Strong interpretability of tabular splits and robustness to monotonic scaling differences.

---

### 2️⃣ HistGradientBoosting (HGB / HGBR)

A histogram-based gradient boosting family designed for large tabular datasets, binning continuous features to accelerate sequential residual boosting.

- **Role:** High-efficiency boosting baseline for structured tabular data.
- **Artifact Format:** Serialized `.pkl` models inside `models/` (`hgb_*.pkl`) and `models/v5/` (`hgb_clf_v5*.pkl`, `hgbr_ordinal_*.pkl`).
- **Key Characteristic:** Fast iterative training on medium-to-large tabular feature matrices while modeling complex feature interactions.

---

### 3️⃣ FNN (Feedforward Neural Network)

A standalone neural baseline trained directly on the engineered tabular features without unsupervised pretraining, establishing the neural performance floor before transfer learning.

- **Role:** Deep learning baseline for comparison against pretrained representations.
- **Artifact Format:** Saved `.keras` models inside `models/` (`fnn_*.keras`) and ordinal variants in `models/v5/` (`fnn_ordinal_71.keras`, `fnn_ordinal_v5.keras`).

---

### 4️⃣ FNN-TL (Transfer Learning via Denoising Autoencoder)

The flagship architecture introduced in RailForecast `v4` (and extended to ordinal training in `models/v5/fnn_tl_ordinal_v5.keras`). Rather than learning directly from raw noisy inputs, **FNN-TL** first pretrains a **Denoising Autoencoder** on the tabular feature space to learn noise-robust latent representations, then transfers the encoder weights into a supervised Feedforward Neural Network.

**Architecture Overview (`v4`):**

```text
Stage 1 — Unsupervised Pretraining (Denoising Autoencoder · 8 epochs)
Noisy 71-Feature Input → Encoder → Latent Representation → Decoder → Reconstructed Input

Stage 2 — Supervised Transfer Learning (FNN-TL · 16 epochs)
71-Feature Input
    ↓
Pretrained Autoencoder Encoder (Transferred Weights)
    ↓
Classification Head with Dropout (0.3)
    ↓
Softmax Output (3 Classes: Low · Medium · High)
    ↓
Train-Only Macro F1 Calibration
```

**Training Configuration (`v4`):**

| Hyperparameter | Value |
|---|---|
| Autoencoder Pretraining | 8 epochs |
| Supervised Training | 16 epochs |
| Warm-up Learning Rate | `1e-3` |
| Fine-tuning Learning Rate | `2e-4` |
| Dropout Rate | `0.3` |
| Batch Size | `1024` |
| Augmentation Scenario | SMOTE + Jitter 2x (train-only) |
| Post-processing | Train-only Macro F1 calibration |

**Result:** **FNN-TL (`v4`)** achieved the strongest confirmed balanced performance in the `v4` suite and is kept in `models/` alongside the `v5` artifacts in `models/v5/`.

---

## 📊 Performance Comparison

### 🏆 Version Progression of Selected Model (`FNN-TL`, v3 → v4)

Evaluated on the held-out test split of **26,864 rows**:

| Iteration | Selected Model & Strategy | Test Accuracy | Test Macro F1 | Delta vs. v3 |
|---|---|---:|---:|---|
| **v3** | FNN-TL (SMOTE + Jitter 2x) | 33.50% | `0.3305` | Baseline |
| **v4** | **FNN-TL (Denoising Autoencoder + SMOTE + Jitter 2x + Macro F1 Calibration)** | **35.66%** | **`0.3420`** | **+2.16 pp Accuracy · +0.0115 Macro F1 (+3.48%)** |

### 📈 Visualization of Model Comparison (`v4` & `v5`)

![Model Performance Comparison v4](assets/model_comparison.png)

```text
Test Accuracy (%) — Confirmed v3 vs v4
FNN-TL v4  ███████████████████████████████████▋   35.66%
FNN-TL v3  █████████████████████████████████▌     33.50%

Test Macro F1 — Confirmed v3 vs v4
FNN-TL v4  ██████████████████████████████████▏    0.3420
FNN-TL v3  █████████████████████████████████      0.3305
```

<details>
<summary><strong>v5 Model Comparison Chart</strong></summary>

![Model Performance Comparison v5](assets/v5/v5_model_comparison.png)

</details>

### 📋 Model Experiment Coverage

All trained models across `v4` and `v5` are logged in JSON artifacts (`models/` and `models/v5/`) and viewable interactively in the Streamlit dashboard.

<details open>
<summary><strong>Model Families Evaluated in v4 Pipeline (12 Total Runs)</strong></summary>

| Architecture | Model Family | Saved Format | Primary Status |
|---|---|---|---|
| Random Forest | Bagging Ensemble | `.pkl` | Comparison baseline (metrics in dashboard & `models/` JSON) |
| HistGradientBoosting | Histogram Boosting | `.pkl` | Comparison baseline (metrics in dashboard & `models/` JSON) |
| FNN | Feedforward Neural Network | `.keras` | Deep learning baseline (metrics in dashboard & `models/` JSON) |
| **FNN-TL** | **Denoising Autoencoder + FNN** | **`.keras`** | **Selected Best v4 (`35.66%` Acc · `0.3420` Macro F1)** |

</details>

### 💻 Training Curves

<details open>
<summary><strong>FNN Training Curves</strong></summary>

![FNN Training Curves](assets/fnn_training_curves.png)

</details>

<details open>
<summary><strong>FNN-TL Training Curves</strong></summary>

![FNN-TL Training Curves](assets/tl_training_curves.png)

</details>

**Complete results:**
- `v4`: [`model_results.json`](models/model_results.json) · [`best_model_info.json`](models/best_model_info.json)
- `v5`: [`v5_results.json`](models/v5/v5_results.json) · [`v5_best_model_info.json`](models/v5/v5_best_model_info.json) · [`meta_v5.json`](models/v5/meta_v5.json)

---

## 🎯 Detailed Per-Class Performance

The classification problem balances three demand tiers—`Low`, `Medium`, and `High`—defined by train-only tertile thresholds across route demand.

- Class-level **Precision**, **Recall**, and **F1-score** across trained models are generated during `train.py` / `train_v5.py` evaluation and exported alongside visualization graphics in `assets/` and `assets/v5/`.
- Macro averaging (**Macro F1**) is prioritized over raw accuracy so that performance on one demand tier cannot mask collapse on the other two tiers.
- Explore full per-class breakdowns and **`v5` Medium-class focus diagnostics** (`assets/v5/v5_medium_focus.png`) inside the repository and Streamlit dashboard (`app.py`).

<details>
<summary><strong>v5 Medium-Class Focus Diagnostic</strong></summary>

![v5 Medium Focus](assets/v5/v5_medium_focus.png)

</details>

---

## 🔍 Error Analysis

Based on the selected **FNN-TL (`v4`)** test accuracy of **35.66%** across the **26,864-row** held-out test set (derived from rounded reported accuracy):

| Metric | Approximate Count (out of 26,864 test rows) | Share |
|---|---:|---:|
| Correct Predictions | ~9,580 | ~35.66% |
| Incorrect Predictions | ~17,284 | ~64.34% |

### Confusion Matrix — Best Overall Model

![Best Model Confusion Matrix v4](assets/best_model_cm.png)

<details>
<summary><strong>Confusion Matrix — v5 Best Model</strong></summary>

![Best Model Confusion Matrix v5](assets/v5/v5_best_cm.png)

</details>

### How to Read Evaluation Artifacts in `assets/`

- Confusion matrix rows correspond to actual demand tiers (`Low`, `Medium`, `High`), while columns correspond to predicted tiers.
- Diagonal cells reflect correctly classified route-date observations; off-diagonal cells highlight boundary confusion (such as `Low ↔ Medium` or `Medium ↔ High`).

### ⚠️ Evaluation Limitations

1. **Intrinsic Noise in Unreserved Demand** — Because unreserved tickets lack fixed seat caps and reservation lead times, routes frequently fluctuate near tertile cutoffs (`Low`/`Medium` and `Medium`/`High`), causing overlapping feature distributions and capping achievable accuracy.
2. **Macro F1 vs. Raw Accuracy Trade-off** — Calibrating probabilities for Macro F1 deliberately encourages balanced predictions across all three tiers rather than defaulting heavily toward a single majority or safer middle class.
3. **Missing External Context** — Weather anomalies, regional strikes, festivals, sudden train cancellations, and competing transport disruptions are not represented in the 13 core UTS 2025 columns.
4. **Static Historical Profiling** — Train-only historical averages cannot capture abrupt structural route changes that occur exclusively during the test horizon.

---

## 📊 Comprehensive Model Comparison

### Strengths & Weaknesses (`v4` Suite)

| Model | Strengths | Weaknesses | Suggested Use |
|---|---|---|---|
| **Random Forest** | Handles non-linear tabular splits well; straightforward ensemble baseline | Larger memory footprint; limited representation smoothing on noisy continuous interactions | Tree-based benchmark |
| **HistGradientBoosting** | Fast binned boosting over 134,320 rows; strong tabular interaction modeling | Sensitive to noisy labels near tertile cutoffs | High-speed tabular benchmark |
| **FNN** | Learns continuous feature combinations end-to-end | Vulnerable to feature noise without representation pretraining | Neural baseline |
| **FNN-TL (v4)** | Pretrained Denoising Autoencoder improves noise resilience; highest confirmed v4 Macro F1 (`0.3420`) and Accuracy (`35.66%`) | Requires two-stage training (8 + 16 epochs) and TensorFlow runtime | **Confirmed v4 benchmark model** |

### 🏆 Model Selection (`v4` Baseline)

- **Best confirmed `v4` model:** **FNN-TL (`v4`)** — trained with **SMOTE + Jitter 2x**, Denoising Autoencoder pretraining (8 epochs + 16 epochs), and train-only Macro F1 calibration.
- **Improvement over `v3`:** **+0.0115 Macro F1** (`+3.48%` relative gain) and **+2.16 percentage points** in held-out Test Accuracy.

---

## 🎨 Key Features

The Streamlit web application (`app.py`) features a clean **ToQger-inspired theme** built for practical exploration and live academic demonstration:

### 🚂 Single Demand Prediction
- Clean **13-column** input form aligned with the dataset structure.
- Automatically transforms user inputs into the full feature inference pipeline using saved training artifacts.
- Outputs predicted demand tier (`Low`, `Medium`, or `High`).

### 📄 Batch CSV Prediction
- Upload a CSV file containing route/calendar rows matching the expected input schema.
- Run bulk demand-tier inference in a single click for multi-route planning or scenario testing.

### 📊 Model Comparison
- Side-by-side comparison across trained model suites (`v4` and `v5` artifacts stored in `models/` and `models/v5/`).
- Highlights the impact of augmentation (**SMOTE + Jitter 2x**), transfer learning, ordinal approaches, and Macro F1 calibration.

### 🗺️ Route Traffic Analytics
- Interactive summaries and traffic visualizations derived from the aggregated CSVs in `data/` and evaluation graphics in `assets/` and `assets/v5/`.

---

## 🚀 Installation

### Prerequisites

- **Python** (compatible with dependencies specified in `pyproject.toml` / `requirements.txt`)
- **PDM** (optional, recommended for local dev) or **pip**
- **Git**

### Step 1: Clone the Repository

```bash
git clone [https://github.com/FathihIm/RailForecast-Unreserved-Railway-Demand-Traffic-Analytics.git](https://github.com/FathihIm/RailForecast-Unreserved-Railway-Demand-Traffic-Analytics.git)
cd RailForecast-Unreserved-Railway-Demand-Traffic-Analytics
```

### Step 2: Install Dependencies

**Option A — Using PDM (recommended):**

```bash
pdm install
```

**Option B — Using pip:**

```bash
pip install -r requirements.txt
```

### Step 3: Verify Local Artifacts

Run the artifact verification script before starting the dashboard:

```bash
pdm run python check_artifacts.py
```

Confirm that the project directories contain the required files:

- `models/` & `models/v5/` — saved `.keras` and `.pkl` model artifacts alongside JSON metadata
- `data/` — aggregated CSV summaries and EDA outputs (8 files)
- `assets/` & `assets/v5/` — generated evaluation charts and diagnostic visuals

### Step 4: (Optional) Reproduce Training or Rebuild Models

```bash
# v4 training pipeline
pdm run python train.py

# v5 training pipeline (ordinal & classifier variants)
pdm run python train_v5.py

# Rebuild scikit-learn serialized models if needed across sklearn versions
pdm run python rebuild_sklearn.py
```

### Step 5: Launch the Streamlit Dashboard

```bash
pdm run streamlit run app.py
```

Open the local URL printed in the terminal (default: `http://localhost:8501`).

---

## 💻 Usage

### Using the Web Dashboard

1. Open the deployed app at [RailForecast Live Demo](https://railforecast-unreserved-railway-demand-traffic-analytics-zphsx.streamlit.app/) or run `pdm run streamlit run app.py` locally.
2. Open **Single Prediction** to enter route and calendar inputs and inspect the predicted demand tier (`Low`, `Medium`, `High`).
3. Switch to **Batch CSV** to score multiple rows at once from an uploaded CSV file.
4. Inspect **Model Comparison** and **Route Traffic Analytics** to review model evaluations and historical congestion patterns.

### Repository Scripts

| File | Purpose |
|---|---|
| `app.py` | ToQger-themed Streamlit analytics and prediction dashboard |
| `train.py` | Main `v4` preprocessing, feature engineering, 12-model training, calibration & export script |
| `train_v4_reference.py` | Reference `v4` training script |
| `train_v5.py` | Extended `v5` training pipeline generating `models/v5/` and `assets/v5/` artifacts |
| `check_artifacts.py` | Sanity-check script verifying required models, metadata, and assets |
| `rebuild_sklearn.py` | Helper script to rebuild scikit-learn `.pkl` artifacts for environment compatibility |

---

## 🌐 Live Demo

### 🚀 Try RailForecast Online

[![Open in Streamlit](https://img.shields.io/badge/Open%20Live%20App-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://railforecast-unreserved-railway-demand-traffic-analytics-zphsx.streamlit.app/)

**Public URL:** https://railforecast-unreserved-railway-demand-traffic-analytics-zphsx.streamlit.app/

Access the deployed web app directly without installing Python locally:

- **Single Prediction:** Interactive input form powered by saved RailForecast model artifacts (`Low`, `Medium`, `High`).
- **Batch CSV Prediction:** Upload route/calendar CSV files for bulk demand-tier scoring.
- **Model Comparison:** Side-by-side metrics across trained runs.
- **Route Traffic Analytics:** Aggregated demand summaries and visualizations from the UTS 2025 dataset.

**Local demo:** `http://localhost:8501` (after running `pdm run streamlit run app.py`).

> The application is an academic prototype built for the Machine Learning UAP, not a real-time ticketing or crowd-control system.

---

## 📁 Project Structure

```text
RailForecast-Unreserved-Railway-Demand-Traffic-Analytics/
│
├── .streamlit/
│   └── config.toml                      # Streamlit theme and app configuration
│
├── assets/
│   ├── v5/
│   │   ├── v5_best_cm.png               # Confusion matrix of the best v5 model
│   │   ├── v5_medium_focus.png          # v5 Medium-class diagnostic visualization
│   │   └── v5_model_comparison.png      # v5 model performance comparison chart
│   ├── best_model_cm.png                # Confusion matrix of the selected v4 best model
│   ├── fnn_training_curves.png          # Training curves for FNN baseline models
│   ├── model_comparison.png             # Performance comparison across v4 models
│   ├── route_sparsity_and_share.png     # Route sparsity and demand share visualization
│   └── tl_training_curves.png           # Training curves for FNN-TL models
│
├── data/
│   ├── agg_demand.csv                   # Aggregated route-level demand dataset (134,320 rows)
│   ├── eda_booking_mode.csv             # EDA summary by booking mode
│   ├── eda_dow.csv                      # EDA summary by day of week
│   ├── eda_fare_dist.csv                # EDA summary of fare distribution
│   ├── eda_hourly.csv                   # EDA summary by hour
│   ├── eda_monthly.csv                  # EDA summary by month
│   ├── eda_routes.csv                   # EDA summary by route
│   └── eda_ticket_pay.csv               # EDA summary by ticket/payment type
│
├── models/
│   ├── v5/
│   │   ├── encoder_v5.keras             # v5 Denoising Autoencoder encoder
│   │   ├── fnn_ordinal_71.keras         # Ordinal FNN (71-feature baseline)
│   │   ├── fnn_ordinal_v5.keras         # Ordinal FNN (v5)
│   │   ├── fnn_tl_ordinal_v5.keras      # Ordinal Transfer Learning FNN (v5)
│   │   ├── hgb_clf_v5.pkl               # HistGradientBoosting Classifier (v5)
│   │   ├── hgb_clf_v5_bal.pkl           # HistGradientBoosting Classifier Balanced (v5)
│   │   ├── hgbr_ordinal_71_poisson.pkl  # HGB Regressor Ordinal 71-feat (Poisson loss)
│   │   ├── hgbr_ordinal_71_sq.pkl       # HGB Regressor Ordinal 71-feat (Squared error)
│   │   ├── hgbr_ordinal_v5_abs.pkl      # HGB Regressor Ordinal v5 (Absolute error)
│   │   ├── hgbr_ordinal_v5_poisson.pkl  # HGB Regressor Ordinal v5 (Poisson loss)
│   │   ├── hgbr_ordinal_v5_sq.pkl       # HGB Regressor Ordinal v5 (Squared error)
│   │   ├── meta_v5.json                 # v5 feature schema and pipeline metadata
│   │   ├── rf_clf_v5.pkl                # Random Forest Classifier (v5)
│   │   ├── scaler_v5.pkl                # Fitted feature scaler (v5, train-only)
│   │   ├── v5_best_model_info.json      # Metadata of the best v5 model
│   │   └── v5_results.json              # Consolidated v5 evaluation metrics
│   ├── best_model_info.json             # Metadata of the selected v4 best model
│   ├── encoder_Baseline.keras           # Denoising Autoencoder encoder (Baseline)
│   ├── encoder_SMOTE.keras              # Denoising Autoencoder encoder (SMOTE)
│   ├── encoder_SMOTE_Jitter.keras       # Denoising Autoencoder encoder (SMOTE + Jitter)
│   ├── fnn_Baseline.keras               # Feedforward NN (Baseline)
│   ├── fnn_SMOTE.keras                  # Feedforward NN (SMOTE)
│   ├── fnn_SMOTE_Jitter.keras           # Feedforward NN (SMOTE + Jitter)
│   ├── fnn_histories.json               # Per-epoch training history for FNN models
│   ├── fnn_tl_Baseline.keras            # Transfer Learning FNN (Baseline)
│   ├── fnn_tl_SMOTE.keras               # Transfer Learning FNN (SMOTE)
│   ├── fnn_tl_SMOTE_Jitter.keras        # Transfer Learning FNN (SMOTE + Jitter)
│   ├── hgb_Baseline.pkl                 # HistGradientBoosting (Baseline)
│   ├── hgb_SMOTE.pkl                    # HistGradientBoosting (SMOTE)
│   ├── hgb_SMOTE_Jitter.pkl             # HistGradientBoosting (SMOTE + Jitter)
│   ├── meta.json                        # Feature schema, thresholds, and v4 metadata
│   ├── model_results.json               # Consolidated evaluation metrics (12 v4 runs)
│   ├── rf_Baseline.pkl                  # Random Forest (Baseline)
│   ├── rf_SMOTE.pkl                     # Random Forest (SMOTE)
│   ├── rf_SMOTE_Jitter.pkl              # Random Forest (SMOTE + Jitter)
│   ├── scaler.pkl                       # Fitted feature scaler (v4, train-only)
│   └── tl_histories.json                # Per-epoch training history for FNN-TL models
│
├── .gitignore                           # Excludes raw datasets and local environment files
├── LICENSE                              # Apache License 2.0
├── README.md                            # Project documentation
├── STATUS_V4_WIP.txt                    # RailForecast v4 progress notes
├── app.py                               # ToQger-themed Streamlit analytics dashboard
├── check_artifacts.py                   # Artifact integrity and schema checker
├── pdm.lock                             # Locked dependency versions for PDM
├── pyproject.toml                       # PDM project & dependency configuration
├── rebuild_sklearn.py                   # Helper to rebuild sklearn .pkl artifacts
├── requirements.txt                     # Pip requirements for deployment (Streamlit Cloud)
├── train.py                             # Preprocessing, v4 training, calibration & export
├── train_v4_reference.py                # Reference v4 training script
└── train_v5.py                          # Extended v5 training script (ordinal & classifiers)
```

---

## 🛠️ Technologies Used

### Machine Learning & Deep Learning

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

### Web Dashboard & Deployment

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Streamlit Cloud](https://img.shields.io/badge/Streamlit%20Cloud-Deployed-FF4B4B?logo=streamlit&logoColor=white)

### Data Processing & Visualization

![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue)

### Environment & Packaging

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PDM](https://img.shields.io/badge/PDM-6C47FF)
![GitHub](https://img.shields.io/badge/GitHub-Version%20Control-181717?logo=github&logoColor=white)

---

## 📈 Future Improvements

### 🔮 Planned Features

1. Integrate external context features—weather forecasts, public holidays, and major festival calendars—to reduce class overlap.
2. Add local explainability (e.g., feature attribution charts) inside the Single Prediction view so users see *why* a route is predicted as `Low`, `Medium`, or `High`.
3. Expand temporal forecasting with sequence-aware models or rolling-window demand trajectories.
4. Automate artifact validation (`check_artifacts.py`) via GitHub Actions before Streamlit Cloud redeploys.

### 🔬 Research Directions

- Further tune ordinal classification and regression losses (`v5` experiments) tailored to ordered demand tiers (`Low < Medium < High`).
- Benchmark gradient-boosted decision trees with expanded hyperparameter search (e.g., Optuna) against deeper tabular neural architectures.
- Investigate time-based rolling validation splits alongside route-stratified splits to stress-test seasonal drift.
- Test post-hoc probability calibration methods (temperature scaling, isotonic regression) against Macro F1 threshold tuning.

---

## 📚 References

### Key Methods & Literature

- Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. Journal of Artificial Intelligence Research, 16, 321–357.
- Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008). *Extracting and Composing Robust Features with Denoising Autoencoders*. Proceedings of ICML.

### Frameworks & Documentation

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://streamlit.io/)
- [PDM Documentation](https://pdm-project.org/)

---

## 👨‍💻 Contributors

### Project Developer

**Fathih Imola Satria** — Machine Learning & Web Application Developer

- Student ID: 202510370110319
- Institution: Universitas Muhammadiyah Malang
- Course: Machine Learning (UAP)
- GitHub: [@FathihIm](https://github.com/FathihIm)

Responsibilities include dataset aggregation and anti-leakage feature engineering, training and calibrating `v4` and `v5` models across tree ensembles and neural architectures, developing and deploying the ToQger-themed Streamlit dashboard, and compiling project documentation.

---

## 📝 License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.

Datasets and third-party libraries remain subject to their respective original licenses and terms of use.

---

## 🙏 Acknowledgments

- Kaggle and dataset contributors for making the Indian Railway UTS 2025 dataset accessible for research and experimentation.
- The Machine Learning course and teaching staff at **Universitas Muhammadiyah Malang**.
- The open-source maintainers behind **TensorFlow**, **Keras**, **Scikit-learn**, **Streamlit**, and **PDM**.

---

## 📞 Contact

### Project Links

- **Repository:** [RailForecast on GitHub](https://github.com/FathihIm/RailForecast-Unreserved-Railway-Demand-Traffic-Analytics)
- **Live Demo:** [RailForecast on Streamlit Cloud](https://railforecast-unreserved-railway-demand-traffic-analytics-zphsx.streamlit.app/)
- **Developer:** [Fathih — GitHub](https://github.com/FathihIm)

---

<div align="center">
  <h3>⭐ Star this repository if you found it helpful!</h3>
  <p>Made for the Machine Learning Final Practical Examination (UAP) — Universitas Muhammadiyah Malang.</p>
</div>

---

## 📊 Quick Stats

<div align="center">

| Metric | Value |
|---|---|
| Best Test Macro F1 (`v4`) | 0.3420 (FNN-TL v4) |
| Best Test Accuracy (`v4`) | 35.66% (FNN-TL v4) |
| Gain Over `v3` | +0.0115 Macro F1 · +2.16 pp Accuracy |
| Model Suites in Repo | `v4` (12 runs in `models/`) + `v5` (13 model files in `models/v5/`) |
| Demand Classes | 3 (`Low`, `Medium`, `High`) |
| Aggregated Dataset Size | 134,320 rows |
| Split (Train / Val / Test) | 85,964 / 21,492 / 26,864 (64% / 16% / 20%) |
| Core Input Columns / Features (`v4`) | 13 columns → 71 features |
| Pretraining / Fine-tuning Epochs (`v4`) | 8 epochs (AE) + 16 epochs (FNN-TL) |
| License | Apache 2.0 |

</div>

---

**Last Updated:** December 2026
