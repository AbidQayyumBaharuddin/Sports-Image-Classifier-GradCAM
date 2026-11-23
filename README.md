# Sports-Image-Classifier-GradCAM

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-F7931E?logo=scikit-learn&logoColor=white)
![Dataset License](https://img.shields.io/badge/Dataset_License-CC0_1.0-lightgrey)
![Course](https://img.shields.io/badge/Course-SAIA_2113-0A66C2)

An end-to-end computer vision and explainable AI (XAI) pipeline that classifies **5 distinct sports** from images using a fine-tuned **ResNet18** convolutional neural network, benchmarks supervised performance against unsupervised **K-Means clustering**, and interprets model decisions with **Grad-CAM** (Gradient-weighted Class Activation Mapping).

---

## Table of Contents
- [Project Overview](#project-overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Dataset & Leak-Free Preprocessing](#dataset--leak-free-preprocessing)
- [Modeling & Explainability Framework](#modeling--explainability-framework)
- [Visualizations & Generated Artifacts](#visualizations--generated-artifacts)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [References](#references)

---

## Project Overview

Visual sports recognition requires distinguishing both athlete posture and scene context (e.g., water lanes, snow slopes, court markings, archery ranges, and lifting platforms) while avoiding background shortcuts. This project investigates three core objectives for **SAIA 2113 (Assignment 1, Parts 1.1 & 2.2)**:

1. **Leak-Free Dataset Curation (`01`)**: Consolidate, deduplicate (MD5 + perceptual hashing), visually inspect, and stratify a balanced 5-class subset (`archery`, `basketball`, `snow_boarding`, `swimming`, `weightlifting`) from the public *100 Sports Image Classification* dataset.
2. **Supervised vs. Unsupervised Learning (`02` & `03`)**: Fine-tune a pretrained **ResNet18** classifier in PyTorch and compare its learned representations and predictive performance against unsupervised **K-Means clustering** ($k = 5$) implemented in scikit-learn.
3. **Visual Explainability (`04`)**: Apply **Grad-CAM** to the final convolutional block of ResNet18 to verify whether predictions rely on sport-relevant foreground cues (equipment, athlete pose) or spurious background artifacts.

---

## Pipeline Architecture

```mermaid
flowchart TD
    A[Kaggle 100 Sports Dataset<br/>Train + Valid + Test Pools] --> B[Filter 5 Target Classes<br/>759 Total Images]
    B --> C[Integrity & Exact Dedup<br/>PIL Verify + MD5 Hash]
    C --> D[Near-Duplicate Removal<br/>64-bit pHash, Hamming ≤ 5]
    D --> E[Visual Audit & Class Balancing<br/>Max 130 Images / Class]
    E --> F[Stratified Split - Seed 42<br/>70% Train / 15% Val / 15% Test]
    
    F --> G[Track A: Supervised Learning<br/>Fine-Tuned ResNet18 - PyTorch]
    F --> H[Track B: Unsupervised Baseline<br/>K-Means Clustering k=5 - scikit-learn]
    
    G --> I[Classification Metrics<br/>Accuracy, Precision, Recall, F1, CM]
    H --> J[Clustering Metrics<br/>ARI, NMI, Silhouette, Purity]
    G --> K[Grad-CAM Saliency Maps<br/>Target Layer4 Activations]
    
    I & J & K --> L[Saved Artifacts<br/>outputs/figures & outputs/metrics]