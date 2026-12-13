# Multimodal Propaganda Severity Detection in Social Media Memes

An end-to-end multimodal machine learning pipeline designed to detect and classify propaganda severity levels across social media memes by combining visual and textual representations.

## Overview & Pipeline Architecture

1. **Dataset Construction & Target Discretization (`01_build.py`):**
   - Processed 950 annotated meme samples into 4 ordinal severity classes based on propaganda intensity thresholds (`6.25` and `10.00`), yielding class distributions of `36`, `404`, `300`, and `210`.
2. **Optical Character Recognition (`02_extract_ocr.py`):**
   - Extracted embedded meme text achieving a `100.00%` detection rate with `0.8528` character similarity against ground-truth annotations.
3. **Multimodal Feature Extraction (`03_extract_clip.py`):**
   - Generated a `1025`-dimensional joint representation combining `512`-d CLIP visual embeddings, `512`-d CLIP text embeddings, and `1`-d cross-modal cosine similarity (`0.3134` mean similarity).
4. **Dimensionality Reduction & Evaluation (`04_train_evaluate.py`):**
   - Evaluated modality ablations (Visual-only, Text-only, and Multimodal fusion) and compared classifiers including Logistic Regression, SVM, Random Forest, and XGBoost.
   - Applied `102`-component PCA and formulated an **Ordinal XGBoost** classifier to account for ordered severity levels, achieving `0.3768` Macro F1 and `0.3028` Quadratic Weighted Kappa (QWK).
5. **Hyperparameter & Model Optimization (`05_optimize_model.py`):**
   - Performed tuning and threshold/parameter optimization for the ordinal classification pipeline.

## Key Experimental Results

| Setup / Model | Accuracy | Macro F1 | QWK |
| :--- | :---: | :---: | :---: |
| Visual Only (CLIP Visual) | 0.4579 | — | — |
| Text Only (CLIP Text) | 0.4474 | — | — |
| Multimodal Fusion (1025-d) | 0.4526 | — | — |
| Logistic Regression | — | 0.3547 | — |
| Nominal XGBoost (102-d PCA) | 0.4421 | 0.3724 | — |
| **Ordinal XGBoost (102-d PCA)** | **0.4316** | **0.3768** | **0.3028** |

## Tech Stack
- **Language:** Python
- **Deep Learning & Embeddings:** PyTorch, OpenAI CLIP, OCR
- **Machine Learning & Data:** `scikit-learn`, `xgboost`, `numpy`, `pandas`, `matplotlib`

## Repository Structure
*Note: Raw meme images and precomputed `.npz` feature matrices are excluded due to dataset licensing and size constraints.*
- `01_build.py` — Dataset parsing, threshold discretization, and target label generation.
- `02_extract_ocr.py` — Automated text extraction from meme images and character-level similarity validation.
- `03_extract_clip.py` — Joint 1025-d visual/text embedding generation and cross-modal cosine similarity computation via CLIP.
- `04_train_evaluate.py` — Dimensionality reduction (PCA), modality ablation experiments, and nominal/ordinal classifier evaluation.
- `05_optimize_model.py` — Model and hyperparameter optimization for ordinal classification.
