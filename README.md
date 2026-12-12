# Medical Image Segmentation Benchmark

A reproducible benchmark for evaluating deep learning architectures in binary medical image segmentation, with a focus on segmentation accuracy, computational efficiency, robustness, and generalization.

## 1. Project Overview

Medical image segmentation aims to identify and delineate anatomical structures or regions of interest at the pixel level.

This project investigates automatic polyp segmentation in endoscopic images using the Kvasir-SEG dataset.

The objective is to implement and compare several segmentation approaches under a consistent experimental protocol, while analyzing their strengths, limitations, and computational requirements.

## 2. Objectives

- Build a reproducible medical image segmentation pipeline.
- Implement a classical segmentation baseline.
- Implement and evaluate U-Net.
- Evaluate DeepLabV3+ and SegFormer.
- Compare segmentation accuracy using complementary metrics.
- Analyze computational efficiency and inference latency.
- Investigate robustness to image degradation.
- Study segmentation performance according to target size.
- Document experimental results and methodological limitations.

## 3. Technology Stack

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- pandas
- Matplotlib
- Git
- Google Colab

## 4. Dataset

### 4.1. Kvasir-SEG

Kvasir-SEG is a publicly available dataset designed for polyp segmentation in gastrointestinal endoscopic images.

Official dataset page:

https://datasets.simula.no/kvasir-seg/

The dataset contains 1,000 endoscopic images and their corresponding segmentation masks.

### 4.2. Dataset Integrity

The automated integrity and exploration pipeline produced the following results:

| Indicator | Value |
|---|---:|
| Images | 1,000 |
| Segmentation masks | 1,000 |
| Valid image-mask pairs | 1,000 |
| Detected integrity issues | 0 |
| Empty masks | 0 |
| Full masks | 0 |
| Exact duplicate groups detected | 0 |

All image-mask pairs passed the implemented integrity checks.

### 4.3. Image Dimensions

| Statistic | Height | Width |
|---|---:|---:|
| Minimum | 352 | 332 |
| Mean | 545.23 | 625.29 |
| Median | 530 | 621 |
| Maximum | 1,072 | 1,920 |
| Standard deviation | 90.69 | 129.62 |

The dataset exhibits heterogeneous spatial resolutions, with a dominant group around 620 x 530 pixels.

![Image dimensions](figures/dataset/image_dimensions.png)

### 4.4. Class Imbalance

| Indicator | Value |
|---|---:|
| Global foreground ratio | 15.64% |
| Global background ratio | 84.36% |
| Background-to-foreground ratio | 5.39:1 |
| Mean foreground ratio per image | 15.39% |
| Median foreground ratio | 11.40% |
| Minimum foreground ratio | 0.47% |
| Maximum foreground ratio | 81.18% |

The dataset exhibits substantial foreground-background imbalance and significant variability in target size.

An all-background prediction would achieve a global pixel accuracy of 84.36%, while obtaining a Dice score and IoU of zero.

This motivates the use of overlap-based metrics as primary evaluation criteria.

![Foreground distribution](figures/dataset/positive_ratio_distribution.png)

### 4.5. Connected Components

| Connected components | Number of masks | Percentage |
|---:|---:|---:|
| 1 | 820 | 82.0% |
| 2 | 163 | 16.3% |
| 3 | 14 | 1.4% |
| 4 | 2 | 0.2% |
| 10 | 1 | 0.1% |

A total of 18% of the masks contain multiple connected components.

Consequently, systematically retaining only the largest connected component could remove valid annotated regions.

![Connected components](figures/dataset/connected_components_distribution.png)

### 4.6. Mask Characteristics

The raw masks contain 19 distinct intensity values:

- Background-related values: 0 to 8.
- Foreground-related values: 246 to 255.

These variations are consistent with lossy JPEG compression artifacts.

Masks are binarized using an intensity threshold of 127:

- Background: intensity <= 127.
- Foreground: intensity > 127.

No arbitrary morphological filtering or connected-component removal is applied during dataset exploration.

### 4.7. Qualitative Observations

Visual inspection revealed several segmentation challenges:

- Specular reflections.
- Non-uniform illumination.
- Low foreground-background contrast.
- Significant target-size variability.
- Multiple disconnected annotated regions.
- Black image borders and occluded areas.
- Embedded textual information.
- Variability in tissue appearance and texture.
- Polygonal annotation boundaries.

These observations motivate robustness experiments and size-stratified evaluation.

### 4.8. Perceptual Similarity Detection and Grouping

Perceptual similarity screening followed by manual review of 196 candidate pairs identified 6 `related` pairs and 190 `unrelated` pairs. Accepted relations are grouped using Union-Find with path compression and union by size (10 passing unit tests).

All 1,000 images are retained in 994 groups: 988 singletons and 6 pairs. Coverage, unique membership and relational consistency checks passed.

### 4.9. Group-aware Stratified Experimental Splitting

Splitting uses random seed 42 and four strata of 250 images defined by quartiles of `positive_ratio`. Each group is assigned entirely to one split, and singletons fill the remaining quotas.

| Stratum | Train | Validation | Test |
|---|---:|---:|---:|
| 0 | 175 | 38 | 37 |
| 1 | 175 | 37 | 38 |
| 2 | 175 | 38 | 37 |
| 3 | 175 | 37 | 38 |
| Total | 700 | 150 | 150 |

| Indicator | Train | Validation | Test |
|---|---:|---:|---:|
| Mean per-image foreground ratio | 15.33% | 15.76% | 15.30% |
| Median foreground ratio | 11.40% | 11.86% | 11.24% |
| Groups | 697 | 148 | 149 |

All ten integrity checks passed: no image or group overlap, no fragmented groups, no missing image or mask files, and no remaining quotas. All three CSV files passed round-trip validation. Their SHA-256 hashes remained identical after rerunning the script in the current local environment.

The manifests `data/splits/train.csv`, `val.csv` and `test.csv` define the shared benchmark split. Validation data will be used for hyperparameter and threshold selection; test data will be reserved for final evaluation.

## 5. Planned Experimental Protocol

### 5.1. Segmentation Approaches

| Approach | Type | Status |
|---|---|---|
| Otsu and K-means baselines | Image processing | Evaluated |
| U-Net | CNN encoder-decoder | Planned |
| DeepLabV3+ | CNN with atrous convolutions | Planned |
| SegFormer | Transformer-based segmentation | Planned |

### 5.2. Evaluation Metrics

Primary metrics:

- Dice coefficient.
- Intersection over Union (IoU).

Secondary metrics:

- Precision.
- Recall.
- F1-score.
- Specificity.
- Pixel accuracy.
- Balanced accuracy.

Macro and micro aggregation are implemented and used for baseline evaluation.

### 5.3. Computational Evaluation

The benchmark will investigate:

- Number of model parameters.
- Training time.
- Inference latency.
- Memory consumption.
- Model storage requirements.

### 5.4. Robustness Evaluation

Planned image perturbations include:

- Gaussian noise.
- Gaussian blur.
- Contrast variations.
- Brightness variations.
- Image quality degradation.

### 5.5. Additional Experiments

Subject to available computational resources:

- Performance stratified by target size.
- Training dataset size ablation.
- Data augmentation ablation.
- Input resolution comparison.
- Accuracy-efficiency trade-off analysis.

## 6. Computational Strategy

The project follows a Local-first, GPU-on-demand strategy.

Local CPU execution is prioritized for:

- Dataset downloading and exploration.
- Data preparation.
- Model implementation.
- Unit testing.
- CPU smoke tests.
- Classical segmentation.
- Visualization and result analysis.

Google Colab GPU resources will primarily be used for computationally intensive model training and evaluation.

The proposed main benchmark resolution is 256 x 256 pixels, with 128 x 128 pixels reserved for lightweight CPU tests.

The final resizing, preprocessing and PyTorch data loading protocol remains to be implemented.

## 7. Repository Structure

```text
medical-image-segmentation-benchmark/
├── data/
│   ├── raw/
│   └── splits/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
├── figures/
│   ├── dataset/
│   └── baselines/
│       └── val/  # 12 PNG
├── results/
│   ├── dataset_statistics.csv
│   ├── dataset_issues.csv
│   ├── perceptual_duplicates_reviewed.csv
│   ├── image_groups.csv
│   └── baselines/
│       ├── val_per_image.csv
│       ├── val_summary.csv
│       ├── val_qualitative_selection.csv
│       ├── test_per_image.csv
│       └── test_summary.csv
├── scripts/
│   ├── download_dataset.py
│   ├── explore_dataset.py
│   ├── visualize_dataset.py
│   ├── check_perceptual_duplicates.py
│   ├── save_duplicate_annotations.py
│   ├── build_image_groups.py
│   ├── create_dataset_splits.py
│   ├── evaluate_baselines.py
│   ├── select_qualitative_examples.py
│   └── visualize_baselines.py
├── src/
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── metrics.py
│   ├── models/
│   │   └── baseline.py
│   └── utils/
│       ├── union_find.py
│       └── visualization.py
├── tests/
│   ├── test_baseline.py
│   ├── test_evaluate_baselines.py
│   ├── test_evaluator.py
│   ├── test_metrics.py
│   ├── test_union_find.py
│   └── test_visualization.py
├── .gitignore
├── requirements.txt
├── README.md
└── README.fr.md
```

The repository structure will evolve progressively as new components are implemented.

Raw datasets, virtual environments, and large generated artifacts are excluded from version control.

## 8. Installation and Usage

Python 3.11 is used in the current local environment.

### 8.1. Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 8.2. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 8.3. Download the Dataset

```powershell
python scripts/download_dataset.py
```

### 8.4. Explore the Dataset

```powershell
python scripts/explore_dataset.py
```

### 8.5. Generate Dataset Visualizations

```powershell
python scripts/visualize_dataset.py
```

The exploration reports are generated in `results/`.

The visualization figures are generated in `figures/dataset/`.

### 8.6. Rebuild Groups and Splits

Using the versioned manual annotations in `results/perceptual_duplicates_reviewed.csv`:

```powershell
python scripts/build_image_groups.py
python scripts/create_dataset_splits.py
python -m unittest discover -s tests -p "test_union_find.py" -v
```

Candidate screening can be rerun with `python scripts/check_perceptual_duplicates.py`. Manual review is not required when reusing the existing annotations.

### 8.7. Evaluate Classical Baselines

```powershell
python scripts/evaluate_baselines.py --split val --seed 42
python scripts/evaluate_baselines.py --split test --configurations otsu_binary kmeans_brighter --seed 42
python -m unittest discover -s tests -v
```

Per-image and aggregate results are saved in `results/baselines/`. Configurations are selected on validation data before test evaluation.

The `select_qualitative_examples.py` and `visualize_baselines.py` scripts select and visualize validation examples. The 12 generated figures are available in `figures/baselines/val/`.

## 9. Project Roadmap

- [x] 0. Segmentation fundamentals
- [x] 1. Evaluation metrics
- [x] 2. Dataset selection and exploration
- [x] 3. Data preparation
- [x] 4. Classical segmentation baseline
- [ ] 5. U-Net architecture
- [ ] 6. Segmentation loss functions
- [ ] 7. U-Net training
- [ ] 8. Qualitative evaluation
- [ ] 9. DeepLabV3+
- [ ] 10. SegFormer
- [ ] 11. Comparative benchmark
- [ ] 12. Robustness evaluation
- [ ] 13. Additional experiments
- [ ] 14. Scientific analysis and project finalization

## 10. Current Results

Completed:

- Local development environment configuration.
- Automated dataset download and extraction.
- Image-mask pairing verification.
- Dataset integrity checks.
- Exact duplicate detection.
- Image dimension analysis.
- Foreground-background distribution analysis.
- Connected-component analysis.
- Automated statistical report generation.
- Automated quantitative and qualitative visualization.
- Visual inspection of selected image-mask pairs.

- Perceptual similarity screening and manual candidate review.
- Union-Find group construction and validation.
- Group-aware stratified splitting, export and SHA-256 validation of all three manifests.

- Implementation of metrics, evaluator and classical baselines.
- Comparison of eight configurations on validation data, followed by test evaluation of `otsu_binary` and `kmeans_brighter`.
- Generation of 12 qualitative validation figures with predicted masks and TP/TN/FP/FN maps.

### 10.1. Baseline Test Results

150 images, 300 predictions, seed 42, local CPU execution.

| Metric | Otsu | K-means |
|---|---:|---:|
| Macro Accuracy | 55.78% | 48.10% |
| Macro Precision | 25.91% | 23.20% |
| Macro Dice | 35.28% | 33.46% |
| Dice standard deviation | 22.84% | 22.34% |
| Micro Dice | 37.02% | 35.15% |
| Macro IoU | 24.14% | 22.67% |
| Micro IoU | 22.72% | 21.32% |
| Mean inference time | 0.58 ms | 103.36 ms |

Otsu achieves a 1.82 percentage-point higher Macro Dice and approximately 179 times lower mean latency in this environment. These measurements do not establish a universal comparison of the algorithms.

### 10.2. Qualitative Analysis

Validation examples show extensive false positives on surrounding tissue, errors associated with reflections and illumination, and difficulties with small lesions. Favorable cases show that sufficient contrast can enable good overlap without learning. Selected examples are not representative estimates of overall performance.

No neural segmentation model has been trained or evaluated yet.

## 11. Methodological Limitations

- All masks in the current dataset contain foreground pixels.
- Performance on entirely negative images cannot be assessed using this dataset alone.
- Patient-level independence between splits has not been established: perceptual groups are not patient identifiers.
- Perceptual screening may miss related images; stratification only ensures balance for the investigated characteristics.
- Split reproducibility has been verified in the current local environment, not across library versions.
- Segmentation annotations may contain uncertainty.
- Acquisition-specific visual artifacts may introduce shortcut learning.
- Classical baselines rely on photometric features and do not explicitly model lesion semantics.
- CPU timings depend on hardware and measurement protocol.
- External validation has not yet been performed.

The project is intended for educational and experimental research purposes, not clinical deployment.

## 12. Dataset Attribution

Jha et al., "Kvasir-SEG: A Segmented Polyp Dataset", International Conference on Multimedia Modeling, 2020.

Dataset ownership and usage conditions remain those of the original providers.

## 13. Author

Kouassi Axel Touré

Engineering student specializing in Digital Imaging at ESIR, University of Rennes.

Double-degree program: INP-HB / ESIR.

## 14. Documentation

French version: [README.fr.md](README.fr.md)

## 15. Project Status

Work in progress.

Current milestone: Classical baselines implemented and evaluated.

Next milestone: U-Net architecture. PyTorch data loading and transforms will be implemented before training.
