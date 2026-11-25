<a id="readme-top"></a>

<div align="center">
  <img src="assets/social-preview.png" alt="Sports Image Classifier — ResNet-18, K-Means and Grad-CAM" width="100%" />

  <h1>Sports Image Classifier · Grad-CAM</h1>
  <p><strong>Classify sports. Discover visual patterns. Explain model predictions.</strong></p>
  <p>End-to-end computer vision and explainable AI pipeline for SAIA 2113 · Machine Learning</p>

  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-K--Means-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-4_Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
  <img alt="Dataset license" src="https://img.shields.io/badge/Dataset-CC0_1.0-64748B?style=for-the-badge" />

  <p><a href="#results-at-a-glance"><strong>Explore results</strong></a> · <a href="#notebook-guide"><strong>Browse notebooks</strong></a> · <a href="#getting-started"><strong>Reproduce the pipeline</strong></a></p>
</div>

---

## Results at a glance

<div align="center">
<table>
  <tr>
    <td align="center"><h2>96.88%</h2><strong>Test accuracy</strong><br/>93 / 96 correct</td>
    <td align="center"><h2>96.89%</h2><strong>Macro F1-score</strong><br/>Across five classes</td>
    <td align="center"><h2>635</h2><strong>Curated images</strong><br/>127 per class</td>
    <td align="center"><h2>92.91%</h2><strong>K-Means purity</strong><br/>k = 5 · full dataset</td>
  </tr>
</table>
</div>

> Results are from the supplied notebook runs and exported metrics, not a benchmark on an independent external dataset. K-Means uses all 635 images; supervised evaluation uses only 96 held-out test images. These figures are not directly comparable as generalization estimates.

<details>
<summary><strong>Table of contents</strong></summary>

- [Project overview](#project-overview)
- [Pipeline architecture](#pipeline-architecture)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Supervised learning](#supervised-learning--resnet-18)
- [Unsupervised learning](#unsupervised-learning--k-means)
- [Explainable AI](#explainable-ai--grad-cam)
- [Notebook guide](#notebook-guide)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Limitations and future work](#limitations-and-future-work)
- [References and attribution](#references-and-attribution)

</details>

## Project overview

This project investigates how supervised learning, unsupervised learning and explainable AI can work together in a sports image classification workflow. It uses a curated subset of the [100 Sports Image Classification dataset](https://www.kaggle.com/datasets/gpiosenka/sports-classification).

| Objective | Approach |
|---|---|
| Predict a sport from an unseen image | ImageNet-pretrained ResNet-18 with a five-class classifier |
| Discover natural groupings without class labels | Independent pretrained CNN embeddings, PCA and K-Means |
| Understand successful and incorrect predictions | Grad-CAM heatmaps and contrastive class maps |
| Support reproducibility | Fixed random seed, stratified split, saved metrics and model checkpoint |

Potential applications include organizing sports media archives and tagging sports imagery for content retrieval. This is a coursework prototype, not a validated production system.

## Pipeline architecture

```mermaid
flowchart TD
    A["Public sports image dataset"] --> B["01 · Curate and clean<br/>MD5 + pHash · balance classes"]
    B --> C["635 images · frozen split<br/>444 train / 95 val / 96 test"]
    C --> D["02 · Supervised branch<br/>Train + validation"]
    D --> E["ResNet-18 transfer learning<br/>12 hyperparameter configurations"]
    E --> F["Held-out test evaluation<br/>96 images"]
    E --> G["Saved model checkpoint"]
    F --> H["04 · Grad-CAM<br/>Selected test predictions"]
    G --> H
    C --> I["03 · Unsupervised branch<br/>All 635 images · labels withheld"]
    I --> J["Original pretrained ResNet-18<br/>512-D embeddings"]
    J --> K["StandardScaler + PCA<br/>50 components"]
    K --> L["K-Means · k = 2–10<br/>Report k = 5 and k = 7"]
    L --> M["Post-fit label comparison<br/>ARI · NMI · purity"]
    classDef data fill:#0f3653,stroke:#38bdf8,color:#ffffff,stroke-width:1.5px
    classDef supervised fill:#30265c,stroke:#a78bfa,color:#ffffff,stroke-width:1.5px
    classDef cluster fill:#075449,stroke:#34d399,color:#ffffff,stroke-width:1.5px
    classDef xai fill:#63314e,stroke:#f472b6,color:#ffffff,stroke-width:1.5px
    class A,B,C data
    class D,E,F,G supervised
    class I,J,K,L,M cluster
    class H xai
```

The clustering branch uses original ImageNet weights, **not** the supervised checkpoint. Ground-truth labels are used only after clustering to evaluate and visualize the resulting groups (with k = 5 also reported as the known class count).

## Dataset and preprocessing

<p align="center"><img src="assets/dataset-strip.png" alt="Examples from the five sports classes in the dataset inspection sheets" width="100%" /></p>

*Illustrative samples from the original visual inspection sheets, before the final balancing step.*

**Source:** G. Piosenka, [100 Sports Image Classification](https://www.kaggle.com/datasets/gpiosenka/sports-classification). The dataset is listed as CC0 1.0 in Notebook 01; consult the original dataset listing and underlying image rights before redistribution.

### Curation journey

| Stage | Removed | Remaining |
|---|---:|---:|
| Pool five selected classes | — | 759 |
| Exact duplicate removal (MD5) | 0 | 759 |
| Near-duplicate removal (pHash, Hamming distance ≤ 5) | 1 | 758 |
| Manual visual screening | 2 | 756 |
| Balance to 127 images per class | 121 | **635** |

The original dataset splits are pooled and recreated to satisfy the required minimum test-set size. Deduplication precedes splitting; MD5 overlap checks verify no identical files occur across the final subsets. These checks reduce leakage risk but do not establish the absence of every possible near-duplicate or shared source.

### Stratified 70 / 15 / 15 split

| Sport | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Archery | 89 | 19 | 19 | 127 |
| Basketball | 89 | 19 | 19 | 127 |
| Snow boarding | 89 | 19 | 19 | 127 |
| Swimming | 88 | 19 | 20 | 127 |
| Weightlifting | 89 | 19 | 19 | 127 |
| **Total** | **444** | **95** | **96** | **635** |

<p align="center"><img src="assets/split_counts.png" alt="Image counts by class across training, validation and test splits" width="75%" /></p>

All classes meet the assignment minimum of 50 images per class and 10 test images per class. The split uses `random_state=42`.

<details>
<summary>View original visual inspection sheets</summary>

[Archery](assets/sample_archery.png) · [Basketball](assets/sample_basketball.png) · [Snow boarding](assets/sample_snow_boarding.png) · [Swimming](assets/sample_swimming.png) · [Weightlifting](assets/sample_weightlifting.png)

</details>

## Supervised learning · ResNet-18

### Training configuration

The model reuses ImageNet features and replaces the original classifier with dropout (0.3) and a five-output linear layer. Images are resized to 224 × 224 and normalized using ImageNet statistics. Random horizontal flipping, rotation (10°) and brightness/contrast jitter (0.2) are applied to training images only.

| Hyperparameter | Values explored | Selected |
|---|---|---|
| Training strategy | Head only, full network | **Head only** |
| Learning rate | 0.001, 0.0003, 0.0001 | **0.001** |
| Batch size | 16, 32 | **16** |
| Optimizer | AdamW | Weight decay 0.0001 |
| Loss | Cross-entropy | Training-derived class weights |

The 12 combinations are ranked by validation accuracy, breaking ties with lower validation loss. Final training permits up to 20 epochs with patience 5; the recorded run stopped after epoch 10 and retained epoch 5. The test set is reserved for final evaluation.

### Held-out test performance

| Metric | Score |
|---|---:|
| Accuracy | **96.88%** |
| Macro precision | 97.04% |
| Macro recall | 96.89% |
| Macro F1-score | 96.89% |

<table>
  <tr>
    <td width="50%" align="center"><a href="assets/training_curves.png"><img src="assets/training_curves.png" alt="Training and validation learning curves" width="100%" /></a><br/><strong>Learning curves</strong></td>
    <td width="50%" align="center"><a href="assets/confusion_matrix.png"><img src="assets/confusion_matrix.png" alt="Five-class test confusion matrix" width="100%" /></a><br/><strong>Confusion matrix</strong></td>
  </tr>
</table>

Three test images were misclassified: snow boarding → archery, basketball → archery, and swimming → basketball. Weightlifting achieved perfect precision and recall on its 19 test images in this run.

<details>
<summary>Per-class results and additional figures</summary>

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Archery | 90.48% | 100.00% | 95.00% | 19 |
| Basketball | 94.74% | 94.74% | 94.74% | 19 |
| Snow boarding | 100.00% | 94.74% | 97.30% | 19 |
| Swimming | 100.00% | 95.00% | 97.44% | 20 |
| Weightlifting | 100.00% | 100.00% | 100.00% | 19 |

[Training augmentation examples](assets/sample_training_batch.png) · [Misclassified test examples](assets/misclassified_examples.png)

</details>

## Unsupervised learning · K-Means

Notebook 03 extracts 512-dimensional embeddings from the original ImageNet-pretrained ResNet-18 (`fc = Identity`). StandardScaler and PCA reduce the features to 50 components, retaining 65.8% of variance. K-Means uses 10 initializations and seed 42, exploring k = 2–10.

<p align="center"><a href="assets/kmeans_elbow_silhouette.png"><img src="assets/kmeans_elbow_silhouette.png" alt="Elbow and silhouette analysis for cluster counts 2 through 10" width="90%" /></a></p>

| Metric | k = 5 (class count) | k = 7 (best silhouette) |
|---|---:|---:|
| Silhouette | 0.1331 | **0.1356** |
| Adjusted Rand Index (ARI) | **0.8304** | 0.7665 |
| Normalized Mutual Information (NMI) | **0.8457** | 0.8114 |
| Majority-class purity | 92.91% | **93.07%** |
| One-to-one Hungarian accuracy | 92.91% | — |

Although k = 7 has the highest silhouette score in the sweep, k = 5 aligns more strongly with the ground-truth classes by ARI and NMI. Both silhouette scores are low, indicating overlapping groups. Purity can favor larger k because multiple clusters may map to the same class.

<table>
  <tr>
    <td width="50%" align="center"><a href="assets/kmeans_tsne_k5.png"><img src="assets/kmeans_tsne_k5.png" alt="t-SNE visualization at k equals 5" width="100%" /></a><br/><strong>k = 5 · visual grouping</strong></td>
    <td width="50%" align="center"><a href="assets/kmeans_tsne_k7.png"><img src="assets/kmeans_tsne_k7.png" alt="t-SNE visualization at k equals 7" width="100%" /></a><br/><strong>k = 7 · visual grouping</strong></td>
  </tr>
</table>

<details>
<summary>Explore cluster composition and representative images</summary>

| k | Contingency table | Images nearest cluster centroids |
|---|---|---|
| 5 | [View matrix](assets/kmeans_contingency_k5.png) | [View sample images](assets/kmeans_cluster_samples_k5.png) |
| 7 | [View matrix](assets/kmeans_contingency_k7.png) | [View sample images](assets/kmeans_cluster_samples_k7.png) |

</details>

## Explainable AI · Grad-CAM

Grad-CAM highlights spatial regions associated with a target class score. Notebook 04 reloads the saved supervised checkpoint and uses PyTorch activation and gradient hooks at `layer4[-1]` to generate normalized, upsampled heatmaps. No model retraining is required.

The recorded run explains **seven test images**: four high-confidence correct predictions from different classes and all three misclassifications. A low-confidence fallback is available if fewer than two misclassifications occur; it was not needed in this run.

<table>
  <tr>
    <td width="46%" align="center"><a href="assets/xai_gradcam_correct.png"><img src="assets/xai_gradcam_correct.png" alt="Grad-CAM for correctly classified sports images" width="100%" /></a><br/><strong>Correct predictions</strong></td>
    <td width="54%" align="center"><a href="assets/xai_gradcam_misclassified.png"><img src="assets/xai_gradcam_misclassified.png" alt="Grad-CAM comparison of predicted and actual classes for misclassifications" width="100%" /></a><br/><strong>Misclassified predictions</strong></td>
  </tr>
</table>

The notebook also records activation focus area, border share, peak location and top-three probabilities. These descriptive measures help investigate possible background shortcuts but do not establish causality. For example, the misclassified snow boarding image has a border activation share of 0.443, above the 0.36 uniform-map reference; this warrants visual inspection rather than a definitive bias claim.

## Notebook guide

Run Notebook 01 first. Notebook 03 can run independently of Notebook 02 after curation; Notebook 04 requires Notebook 02's checkpoint and prediction CSV.

| # | Notebook | Responsibility | Main outputs |
|---|---|---|---|
| 01 | [Data and split](notebooks/01_data_and_split.ipynb) | Curation, deduplication, balance, stratified split | `curated_dataset.zip`, `split_manifest.csv`, cleaning log |
| 02 | [Supervised training](notebooks/02_supervised_training.ipynb) | Preprocessing, validation search, training, evaluation | `best_model.pth`, test metrics, predictions, learning curves |
| 03 | [K-Means](notebooks/03_kmeans.ipynb) | Independent features, PCA, clustering and evaluation | K-sweep, cluster assignments, metrics, plots |
| 04 | [Explainable AI](notebooks/04_xai.ipynb) | Grad-CAM and failure-case exploration | Selected images, heatmap statistics, XAI figures |

## Repository structure

```text
Sports-Image-Classifier-GradCAM/
├── README.md
├── assets/                      # README banner and display-size result figures
├── notebooks/
│   ├── 01_data_and_split.ipynb
│   ├── 02_supervised_training.ipynb
│   ├── 03_kmeans.ipynb
│   └── 04_xai.ipynb
├── data/                        # Extract curated_dataset.zip here
│   ├── raw/                     # Clean, balanced images
│   ├── split/
│   │   ├── train/<class>/
│   │   ├── val/<class>/
│   │   └── test/<class>/
│   └── split_manifest.csv
└── outputs/
    ├── figures/                 # Original experiment figures
    ├── metrics/                 # CSVs and library version records
    └── models/
        └── best_model.pth       # Generated by Notebook 02
```

This is the intended layout based on the notebook path configuration. Generated files appear after running the relevant notebooks or extracting their output archives. `assets/` contains documentation copies, separate from experiment outputs.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/AbidQayyumBaharuddin/Sports-Image-Classifier-GradCAM.git
cd Sports-Image-Classifier-GradCAM
```

The repository URL comes from the notebook configuration; update it if your repository is renamed or access differs.

### 2. Set up the Python environment

Use a compatible Python 3 environment and install PyTorch/torchvision for your CPU or CUDA setup using the [official installation selector](https://pytorch.org/get-started/locally/). Then install the remaining dependencies:

```bash
python -m pip install jupyter numpy pandas matplotlib pillow imagehash scikit-learn scipy kagglehub
```

Recorded runs used Python 3.13, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3, Matplotlib 3.10.0 and Pillow 11.3.0. GPU/CPU PyTorch builds differed between runs. Consult the exported `library_versions_notebook*.txt` files for run-specific versions; the commands above are a setup guide, not a fully pinned environment lockfile.

### 3. Prepare data and execute

- In Notebook 01, choose `DATA_SOURCE = "kagglehub"` or configure `ZIP_PATH` for your locally available dataset ZIP. In Colab, mount Drive if using Drive storage.
- Run Notebook 01 and extract `curated_dataset.zip` into the repository's `data/` folder, so that `data/split/train`, `data/split/val` and `data/split/test` exist.
- Open the remaining notebooks from the repository root or `notebooks/` and execute their cells in order. A CUDA GPU is recommended for training but the clustering and XAI runs also support CPU.
- For Colab, follow the notebook-specific clone/upload steps and copy output archives back to your repository. Keep tokens outside notebook source and use interactive authentication or a secure secret store.

```bash
jupyter notebook
```

Before running Notebook 04, verify that `outputs/models/best_model.pth` and `outputs/metrics/test_predictions.csv` exist. Only load trusted PyTorch checkpoints. Internet access may be required for dataset and pretrained-weight downloads.

## Limitations and future work

- The curated subset is small and drawn from one public dataset; performance on different cameras, venues, lighting and unseen image sources is not established.
- Deduplication reduces leakage risk; a source- or event-grouped split would further test generalization.
- The supervised held-out accuracy and full-dataset post-hoc clustering purity use different evaluation protocols. A held-out clustering evaluation would provide a stronger comparison.
- Grad-CAM is a coarse, class-specific attribution technique, not proof of causal reasoning. Additional attribution methods and perturbation tests could strengthen interpretation.
- Future work could include more classes, external validation, calibration, alternative feature representations and more extensive tuning.

## References and attribution

- G. Piosenka, [100 Sports Image Classification](https://www.kaggle.com/datasets/gpiosenka/sports-classification), Kaggle. Dataset license recorded in the notebook: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- K. He, X. Zhang, S. Ren and J. Sun, [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), CVPR 2016.
- R. R. Selvaraju et al., [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391), ICCV 2017.
- [PyTorch](https://pytorch.org/) · [torchvision](https://docs.pytorch.org/vision/) · [scikit-learn](https://scikit-learn.org/) · [Shields.io](https://shields.io/).
- README organization inspired by [Best-README-Template](https://github.com/othneildrew/Best-README-Template).

**Project context:** SAIA 2113 — Machine Learning, Faculty of Artificial Intelligence, Universiti Teknologi Malaysia. This repository is an academic project. The dataset license is distinct from the source-code license; no source-code license is asserted here. The banner is AI-generated promotional artwork; the result gallery contains actual supplied notebook outputs (resized for display). The dataset strip uses crops from the visual inspection sheets.

<p align="right"><a href="#readme-top">Back to top ↑</a></p>
