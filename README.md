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
%%{init: {'flowchart': {'padding': 14, 'nodeSpacing': 28, 'rankSpacing': 38}}}%%
flowchart TB
    subgraph S1["Stage 1 · Leak-Free Data Curation (Notebook 01)"]
        direction LR
        A["1. Pool & Filter<br/>5 Sport Classes<br/>759 Raw Images"]
        B["2. Clean & Dedup<br/>PIL Verification<br/>MD5 & pHash ≤ 5"]
        C["3. Cap & Split<br/>Max 130 / Class<br/>647 Clean Images<br/>70/15/15 Split"]
        A --> B --> C
    end

    subgraph S2["Stage 2 · Model Training (Notebooks 02 & 03)"]
        direction LR
        D["Supervised CNN<br/>ResNet18<br/>ImageNet Weights<br/>5-Class Head"]
        E["Unsupervised<br/>K-Means (k = 5)<br/>Label-Free Fit<br/>Label Alignment"]
    end

    subgraph S3["Stage 3 · Evaluation & XAI (Notebooks 02–04)"]
        direction LR
        F["Classifier Eval<br/>Accuracy & F1<br/>Precision/Recall<br/>Confusion Matrix"]
        G["Grad-CAM XAI<br/>Layer4 Gradients<br/>Saliency Maps<br/>Error Inspection"]
        H["Clustering Eval<br/>ARI & NMI<br/>Silhouette Score<br/>Cluster Purity"]
    end

    S1 --> D
    S1 --> E
    D --> F
    D --> G
    E --> H

    style S1 fill:transparent,stroke:#64748b,stroke-dasharray:4 4
    style S2 fill:transparent,stroke:#64748b,stroke-dasharray:4 4
    style S3 fill:transparent,stroke:#64748b,stroke-dasharray:4 4

    classDef curation fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef sup fill:#1e1b4b,stroke:#818cf8,stroke-width:1.5px,color:#f8fafc
    classDef unsup fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
    classDef xai fill:#3b0764,stroke:#c084fc,stroke-width:1.5px,color:#f8fafc

    class A,B,C curation
    class D,F sup
    class E,H unsup
    class G xai
```