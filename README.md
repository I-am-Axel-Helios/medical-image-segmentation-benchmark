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
- PyYAML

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

## 5. Experimental Protocol

### 5.1. Segmentation Approaches

| Approach | Type | Status |
|---|---|---|
| Otsu and K-means baselines | Image processing | Evaluated |
| U-Net | CNN encoder-decoder | Training and validation/test evaluation completed |
| DeepLabV3+ | CNN with atrous convolutions | Training and validation/test evaluation completed |
| SegFormer | Transformer-based segmentation | Training and validation/test evaluation completed |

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

Macro and micro aggregation are used for baselines, U-Net, DeepLabV3+ and SegFormer.

### 5.3. Computational Evaluation

The benchmark will investigate:

- Number of model parameters.
- Training time.
- Inference latency.
- Memory consumption.
- Model storage requirements.

### 5.4. Robustness Evaluation

Evaluated image perturbations include:

- Gaussian noise.
- Gaussian blur.
- Contrast variations.
- Brightness variations.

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

The target resolution is 256 x 256 pixels, validated on CPU with U-Net and DeepLabV3+. Lightweight tests primarily use synthetic tensors with reduced spatial resolution and model width.

The PyTorch pipeline uses RGB images normalized to [0, 1], binary masks resized using nearest-neighbor interpolation, and synchronized geometric augmentations. Augmentations are restricted to training. The Colab launcher restores the dataset from Google Drive, validates splits, and persists checkpoints and results on Drive.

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
│   ├── robustness/  # 6 PNG
│   ├── benchmark/  # 8 PNG
│   ├── dataset/
│   ├── baselines/
│   │   └── val/  # 12 PNG
│   ├── unet_bce_dice/  # 5 training PNG
│   │   └── val/  # 16 PNG
│   ├── deeplabv3plus_bce_dice/
│   │   └── val/  # 16 PNG
│   └── segformer_bce_dice/
│       └── val/  # 16 PNG
├── results/
│   ├── robustness/
│   │   └── comparison/  # 5 CSV
│   ├── benchmark/  # 6 CSV
│   ├── dataset_statistics.csv
│   ├── dataset_issues.csv
│   ├── perceptual_duplicates_reviewed.csv
│   ├── image_groups.csv
│   ├── baselines/
│   │   ├── val_per_image.csv
│   │   ├── val_summary.csv
│   │   ├── val_qualitative_selection.csv
│   │   ├── resized_256x256/  # harmonized val/test CSV
│   │   ├── test_per_image.csv
│   │   └── test_summary.csv
│   ├── unet_bce_dice/
│   │   ├── config.yaml
│   │   ├── history.csv
│   │   ├── evaluation/
│   │   │   ├── val_per_image.csv
│   │   │   ├── val_summary.csv
│   │   │   ├── test_per_image.csv
│   │   │   └── test_summary.csv
│   │   └── analysis/
│   │       └── val/
│   │           ├── dice_statistics.csv
│   │           ├── dice_distribution.csv
│   │           ├── area_statistics.csv
│   │           ├── pixel_statistics.csv
│   │           └── stratum_statistics.csv
│   ├── deeplabv3plus_bce_dice/
│   │   ├── config.yaml
│   │   ├── history.csv
│   │   ├── evaluation/
│   │   │   ├── val_per_image.csv
│   │   │   ├── val_summary.csv
│   │   │   ├── test_per_image.csv
│   │   │   ├── test_summary.csv
│   │   │   └── val_qualitative_selection.csv
│   │   └── analysis/
│   │       └── val/  # 5 CSV reports
│   └── segformer_bce_dice/
│       ├── config.yaml
│       ├── history.csv
│       ├── evaluation/
│       │   ├── val_per_image.csv
│       │   ├── val_summary.csv
│       │   └── val_qualitative_selection.csv
│       └── analysis/
│           └── val/  # 5 CSV reports
├── configs/
│   ├── unet.yaml
│   ├── deeplabv3plus.yaml
│   └── segformer.yaml
├── notebooks/
│   └── colab_launcher.ipynb
├── checkpoints/
│   ├── unet_bce_dice/  # best.pt, last.pt (local / Drive)
│   ├── deeplabv3plus_bce_dice/  # checkpoints (outside Git)
│   └── segformer_bce_dice/  # checkpoints (outside Git)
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
│   ├── visualize_baselines.py
│   ├── train.py
│   ├── plot_training_history.py
│   ├── evaluate_model.py
│   ├── select_model_examples.py
│   ├── visualize_model_predictions.py
│   ├── evaluate_robustness.py
│   ├── compare_robustness.py
│   ├── compare_models.py
│   └── analyze_segmentation_errors.py
├── src/
│   ├── datasets/
│   │   ├── dataset.py
│   │   ├── transforms.py
│   │   └── dataloaders.py
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   └── inference.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── unet.py
│   │   ├── deeplabv3plus.py
│   │   ├── segformer.py
│   │   └── factory.py
│   ├── training/
│   │   ├── losses.py
│   │   ├── trainer.py
│   │   └── callbacks.py
│   └── utils/
│       ├── union_find.py
│       ├── benchmark_visualization.py
│       └── visualization.py
├── tests/
│   ├── test_baseline.py
│   ├── test_evaluate_baselines.py
│   ├── test_evaluator.py
│   ├── test_losses.py
│   ├── test_metrics.py
│   ├── test_unet.py
│   ├── test_union_find.py
│   ├── test_visualization.py
│   ├── test_dataset.py
│   ├── test_transforms.py
│   ├── test_dataloaders.py
│   ├── test_callbacks.py
│   ├── test_train.py
│   ├── test_trainer.py
│   ├── test_inference.py
│   ├── test_deeplabv3plus.py
│   ├── test_segformer.py
│   ├── test_factory.py
│   ├── test_compare_robustness.py
│   ├── test_compare_models.py
│   └── test_analyze_segmentation_errors.py
├── .gitignore
├── requirements.txt
├── README.md
└── README.fr.md
```

This tree shows the main confirmed files and is not exhaustive. The repository structure will evolve progressively as new components are implemented.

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

### 8.8. Validate U-Net

From the repository root:

```powershell
python -m unittest discover -s tests -p "test_unet.py" -v
python -m unittest discover -s tests -v
```

These commands run the 66 U-Net tests and the full suite (1,354 tests discovered at the DeepLabV3+ configuration milestone), respectively. U-Net-specific tests require neither a GPU nor a dataset download.

### 8.9. Validate loss functions

From the repository root:

```powershell
python -m unittest discover -s tests -p "test_losses.py" -v
python -m unittest discover -s tests
```

On CPU, the device mismatch test is skipped when CUDA is unavailable.

### 8.10. Train U-Net and visualize training history

Open `notebooks/colab_launcher.ipynb` in Google Colab with a GPU. Configure the Git reference and Google Drive storage, then run preparation, validation and training cells. The launcher supports Windows archive restoration (normalized path separators), persistent checkpoints and resuming training.

After copying `results/unet_bce_dice/` back to the local machine:

```powershell
python -m scripts.plot_training_history --history results/unet_bce_dice/history.csv --output-dir figures/unet_bce_dice --dpi 150
python -m unittest discover -s tests -v
```

### 8.11. U-Net evaluation and error analysis

The `evaluate_model.py`, `select_model_examples.py` and `visualize_model_predictions.py` scripts evaluate, select and visualize predictions. Use `--help` to inspect their arguments. After generating the per-image CSV, run:

```powershell
python -m scripts.analyze_segmentation_errors --results results/unet_bce_dice/evaluation/val_per_image.csv --split data/splits/val.csv --output-dir results/unet_bce_dice/analysis/val
python -m unittest discover -s tests
```

### 8.12. DeepLabV3+ Training and Evaluation

Reuse the Colab launcher with `configs/deeplabv3plus.yaml` and the `deeplabv3plus_bce_dice` experiment. Keep checkpoints separate from U-Net. The model factory selects the architecture from the configuration. Both models share evaluation and visualization scripts; inspect their arguments using `--help`.

```powershell
python -m unittest discover -s tests -p "test_deeplabv3plus.py" -v
python -m unittest discover -s tests -p "test_factory.py" -v
python -m scripts.analyze_segmentation_errors --results results/deeplabv3plus_bce_dice/evaluation/val_per_image.csv --split data/splits/val.csv --output-dir results/deeplabv3plus_bce_dice/analysis/val
```

### 8.13. SegFormer Training and Evaluation

Reuse the Colab launcher with `configs/segformer.yaml` and the `segformer_bce_dice` experiment. Keep checkpoints on Drive, separate from other experiments. Use the shared evaluation and visualization scripts.

```powershell
python -m unittest discover -s tests -p "test_segformer.py" -v
python -m unittest discover -s tests -p "test_factory.py" -v
python -m scripts.analyze_segmentation_errors --results results/segformer_bce_dice/evaluation/val_per_image.csv --split data/splits/val.csv --output-dir results/segformer_bce_dice/analysis/val
```

### 8.14. Reproduce the Comparative Benchmark

From the repository root, after retrieving validation and test CSVs for all three models and the 256 x 256 baselines:

```powershell
python -m scripts.compare_models --output-dir results/benchmark --figures-dir figures/benchmark --plot-split test --dpi 150
python -m unittest discover -s tests -p "test_compare_models.py" -v
python -m unittest discover -s tests -v
```

### 8.15. Reproduce the Robustness Benchmark

After retrieving robustness results for all five methods, consolidate CSVs and figures locally:

```powershell
python -m scripts.compare_robustness --root-dir . --output-dir results/robustness/comparison --figures-dir figures/robustness --dpi 150
python -m unittest discover -s tests -p "test_compare_robustness.py" -v
python -m unittest discover -s tests -q
```

## 9. Project Roadmap

- [x] 0. Segmentation fundamentals
- [x] 1. Evaluation metrics
- [x] 2. Dataset selection and exploration
- [x] 3. Data preparation
- [x] 4. Classical segmentation baseline
- [x] 5. U-Net architecture
- [x] 6. Segmentation loss functions
- [x] 7. U-Net training
- [x] 8. Qualitative and quantitative evaluation
- [x] 9. DeepLabV3+
- [x] 10. SegFormer
- [x] 11. Comparative benchmark
- [x] 12. Robustness evaluation
- [ ] 13. Additional experiments (optional, deferred)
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

- Modular U-Net implementation and technical validation.
- Successful execution of 66 new tests and all 455 regression tests on CPU.

### 10.1. Historical Baseline Test Results (Native Resolution)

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

### 10.3. U-Net Architecture and Technical Validation

The `src/models/unet.py` module implements a configurable U-Net initialized without pretrained weights. It includes `DoubleConv` (two 3 x 3 convolutions each followed by Batch Normalization and ReLU), `Down` (MaxPool2d followed by DoubleConv), `Up` (transposed convolution, skip connection concatenation and DoubleConv), and `UNet` (assembly and 1 x 1 segmentation head).

| Characteristic | Reference configuration |
|---|---:|
| Input / output channels | 3 / 1 |
| Base channels | 32 |
| Encoder channel progression | 32, 64, 128, 256, 512 |
| Decoder channel progression | 256, 128, 64, 32 |
| Skip connections | 4 |
| Trainable parameters | 7,763,041 |
| FP32 parameter memory only | 29.61 MiB |
| Target resolution | 256 x 256 |

The model accepts NCHW tensors with spatial dimensions that are positive multiples of 16. It returns raw logits without a final sigmoid or threshold. The bottleneck Batch Normalization constraint is checked in training mode.

| Test suite | Passing tests |
|---|---:|
| DoubleConv | 10/10 |
| Down | 10/10 |
| Up | 15/15 |
| UNet | 24/24 |
| Technical training and serialization | 7/7 |
| Total U-Net | 66/66 |
| Full suite | 455/455 |

Tests cover tensor shapes, parameters, invalid inputs, logits, numerical stability, backpropagation, Adam weight updates, `state_dict` saving and loading, and CPU inference at the target resolution. The U-Net suite took 7.434 s and the full suite took 30.938 s in the local environment. No Colab compute units were consumed for this milestone.

Optimization steps use synthetic data and BCEWithLogitsLoss for technical validation. These tests precede the actual training described in Section 10.5.

### 10.4. Loss Functions and Technical Validation

- BCE and weighted BCE available through `torch.nn.BCEWithLogitsLoss` (`pos_weight` for weighting).
- `SoftDiceLoss`: internal sigmoid, image-wise Dice averaged across the batch, configurable epsilon (10⁻⁶ by default) in numerator and denominator.
- `BCEDiceLoss`: alpha × BCE + (1 − alpha) × Dice, with configurable alpha (0.5 by default).
- Dice computations use at least FP32 for FP16/BF16 inputs while preserving FP64.
- Focal Loss studied theoretically; implementation deferred.

| Synthetic smoke test | Value |
|---|---:|
| BCE | 0.337539 |
| Soft Dice Loss | 0.277778 |
| BCE + Dice Loss | 0.307658 |

Gradients were finite, non-zero and had the expected signs on this example.

| Suite | Passed | Skipped | CPU duration (s) |
|---|---:|---:|---:|
| Loss functions | 57 | 1 | 2.814 |
| Full suite | 512 | 1 | 26.470 |

No failures or errors. The CUDA test is skipped on the local machine. The combined loss has since been used with GPU AMP (Section 10.5). Experimental comparison of losses remains pending.

### 10.5. U-Net Training on Kvasir-SEG

The pipeline includes a PyTorch Dataset, transforms, DataLoaders, a reusable training engine, AMP mixed precision, early stopping, and checkpoint saving/resuming. The predefined splits (700/150/150) were validated on Colab with no image or group overlap.

| Configuration | Value |
|---|---:|
| GPU | Tesla T4 |
| Resolution | 256 x 256 |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Loss | BCE + Dice (0.5 / 0.5) |
| Seed | 42 |
| Mixed precision | FP16 AMP |
| Epochs | 30 |
| Best epoch (validation Macro Dice) | 30 |
| Segmentation threshold | 0.5 |

| Metric | Validation, epoch 30 |
|---|---:|
| Macro Dice | 74.8962% |
| Micro Dice | 75.1933% |
| Macro IoU | 64.6822% |
| Micro IoU | 60.2478% |
| Loss | 0.252273 |

Training loss decreases from 0.607491 to 0.254665 and validation loss from 0.599270 to 0.252273. Validation Macro Dice gains 64.19 percentage points. A temporary drop at epoch 13 is followed by recovery at epoch 14; its cause has not been established. No obvious sustained overfitting is observed, but full convergence and external generalization have not been demonstrated.

Validation Macro Dice exceeds Otsu (35.89%) and K-means (34.40%). This comparison is preliminary: baselines use native resolution, whereas U-Net uses 256 x 256 images. The harmonized benchmark is now reported in Section 10.11.

| Computational measurement | Value |
|---|---:|
| Training time | 333.05 s |
| Validation time | 40.92 s |
| Total computation time | 373.97 s |
| Mean epoch duration | 12.47 s |
| Total session duration | 7.42 min |
| Size of each full checkpoint | 89.03 MiB |

The `best.pt` and `last.pt` files are stored outside Git. Training history contains 30 rows and 53 columns with no missing values. All 21 selected GPU tests and all 44 visualization tests passed. The final local suite discovered 789 tests: 784 passed, 5 skipped, no failures or errors (28.672 s).

![Loss curves](figures/unet_bce_dice/loss_curves.png)

![Dice curves](figures/unet_bce_dice/dice_curves.png)

![IoU curves](figures/unet_bce_dice/iou_curves.png)

![Generalization gap](figures/unet_bce_dice/generalization_gap.png)

![Epoch duration](figures/unet_bce_dice/epoch_duration.png)

### 10.6. U-Net Qualitative and Quantitative Evaluation

Evaluation outside the training loop on all 150 validation images at 256 x 256 pixels and threshold 0.5. All 150 identifiers are unique and results contain no missing values. The metrics below come from this evaluation, separately from epoch-30 AMP metrics.

| Metric | Value |
|---|---:|
| Evaluated images | 150 |
| Macro Dice | 74.8916% |
| Dice standard deviation | 24.2275% |
| Median Dice | 83.7174% |
| Maximum Dice | 97.3443% |
| Dice ≥ 0.90 | 46 (30.67%) |
| Dice ≥ 0.80 | 86 (57.33%) |
| Dice ≥ 0.70 | 106 (70.67%) |
| Dice < 0.50 | 21 (14%) |
| Zero Dice | 3 (2%) |
| Micro Dice | 75.1833% |
| Undersegmented images | 89 (59.33%) |
| Oversegmented images | 61 (40.67%) |
| Global relative area error | −23.7356% |
| FN share of errors | 77.1308% |

#### Size-stratified analysis

| Stratum | Images | Macro Dice | Macro Precision | Macro Recall | Global area error |
|---|---:|---:|---:|---:|---:|
| 0 | 38 | 68.04% | 63.66% | 81.79% | +36.45% |
| 1 | 37 | 80.02% | 78.39% | 84.64% | +8.43% |
| 2 | 38 | 81.79% | 91.62% | 77.77% | −15.23% |
| 3 | 37 | 69.71% | 95.66% | 60.43% | −42.37% |

Strata are defined by foreground pixel proportion, not physical size. Intermediate strata achieve the highest mean Dice. All three empty predictions occur in stratum 0; 35 of 37 images in stratum 3 are undersegmented by area. The 522,367 FN exceed the 154,881 FP (ratio 3.37). Mean per-image relative area error (+0.21%) masks opposing errors: mean absolute relative area error reaches 37.98%. These observations are descriptive and do not establish the causes of errors.

Sixteen qualitative figures are available in `figures/unet_bce_dice/val/` and five CSV reports in `results/unet_bce_dice/analysis/val/`. Selected examples alone are not representative. The local suite discovered 1,126 tests: 1,120 passed, 6 skipped, no failures or errors, in 32.627 s. Skipped tests do not constitute validation. No Colab compute units were consumed during this section.

### 10.7. DeepLabV3+ Architecture and Technical Validation

`src/models/deeplabv3plus.py` implements DeepLabV3+ with a ResNet-50 backbone, five-branch ASPP (1 x 1 convolution, atrous convolutions with rates 6, 12 and 18, and global pooling), and a decoder combining low- and high-level features. The model returns logits at input resolution. `src/models/factory.py` provides shared model construction for training and inference.

The reference configuration uses 40,347,041 parameters, output stride 16, 256 ASPP channels, 48 low-level projection channels and 256 decoder channels. Training uses no pretrained weights and the BCE + Dice pipeline on a T4 GPU. Technical validation includes 199 architecture tests and 26 factory tests. Before training, the local suite discovered 1,354 tests: 1,348 passed, 6 skipped, no failures.

### 10.8. DeepLabV3+ Evaluation and Preliminary Comparison

Evaluation on the same 150 validation images as U-Net, at 256 x 256 pixels. Training configuration and history are available in `results/deeplabv3plus_bce_dice/`.

| Metric | U-Net | DeepLabV3+ |
|---|---:|---:|
| Macro Dice | 74.8916% | 81.0161% |
| Dice standard deviation | 24.23% | 19.81% |
| Median Dice | 83.72% | 88.94% |
| Maximum Dice | 97.34% | 98.42% |
| Dice ≥ 0.90 | 46 | 73 |
| Dice < 0.50 | 21 | 13 |
| Zero Dice | 3 | 0 |
| Undersegmented images by area | 89 | 47 |
| Oversegmented images by area | 61 | 103 |
| False positive pixels | 154,881 | 303,367 |
| False negative pixels | 522,367 | 281,032 |
| Global relative area error | −23.74% | +1.44% |
| Mean absolute relative area error | 37.98% | 48.82% |

DeepLabV3+ improves Macro Dice by 6.12 percentage points and reduces score dispersion. False negatives decrease, but false positives increase. Global predicted area is close to annotated area, without guaranteeing better per-image area estimates: opposing errors can cancel out.

#### Size-stratified analysis

| Stratum | Images | U-Net Macro Dice | DeepLabV3+ Macro Dice | DeepLabV3+ Precision | DeepLabV3+ Recall | DeepLabV3+ Global area error |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 38 | 68.04% | 72.55% | 64.86% | 94.27% | +102.70% |
| 1 | 37 | 80.02% | 80.80% | 77.77% | 88.78% | +29.42% |
| 2 | 38 | 81.79% | 87.38% | 86.78% | 91.08% | +8.42% |
| 3 | 37 | 69.71% | 83.39% | 92.03% | 78.39% | −19.97% |

The improvement is particularly pronounced in stratum 3 (+13.68 percentage points). Stratum 0 remains challenging: 36 of 38 images are oversegmented by area. These results describe the trained models and do not isolate the causal effect of ASPP or the backbone.

Sixteen qualitative figures are available in `figures/deeplabv3plus_bce_dice/val/` and five statistical reports in `results/deeplabv3plus_bce_dice/analysis/val/`. Final test benchmarking is reported in Section 10.11; robustness results are reported in Section 10.12.

### 10.9. SegFormer Architecture and Training

`src/models/segformer.py` implements SegFormer-B0 with a hierarchical Mix Transformer encoder, overlapping patch embeddings, spatial-reduction attention, MixFFN and a multiscale MLP decoder. Binary logits are interpolated to input resolution. The configuration has 3,714,401 parameters.

Training on a Tesla T4 uses 700 training and 150 validation images, 256 x 256 resolution, batch size 8, seed 42, AdamW (learning rate 0.001, weight decay 0.0001), BCE + Dice (alpha 0.5, epsilon 1e-6), AMP, training augmentation, encoder dropout 0 and decoder dropout 0.1, projection dimension 256, patience 7 and threshold 0.5. All 30 epochs were completed; epoch 29 was best (75.9989% validation Macro Dice in training history). Training loss decreases from 0.547038 to 0.257230; validation loss from 0.729962 to 0.299757, with a minimum of 0.247269 at epoch 29. Recorded training and validation time totals 284.92 s; session duration is 5.10 min. The best.pt and last.pt checkpoints remain outside Git.

### 10.10. SegFormer Evaluation and Error Analysis

Re-evaluation of best.pt on 150 validation images at 256 x 256 and threshold 0.5.

| Metric | SegFormer |
|---|---:|
| Macro Accuracy | 92.5279% |
| Macro Precision | 82.4003% |
| Macro Recall | 78.0932% |
| Macro Specificity | 97.6195% |
| Macro Balanced Accuracy | 87.8564% |
| Macro Dice | 75.9992% |
| Micro Dice | 73.4831% |
| Macro IoU | 64.8791% |
| Micro IoU | 58.0817% |
| Dice std | 19.5690% |
| Mean inference latency | 9.269 ms |
| Median inference latency | 9.122 ms |

Median Dice is 82.82%, with 17 images below 0.5, 104 at or above 0.7 and 52 at or above 0.9. No zero Dice or empty predictions. The 84 undersegmented and 66 oversegmented images yield a global area error of −21.08%, despite a mean per-image relative area error of +8.06%. Of 734,537 incorrect pixels, 530,477 are false negatives (72.22%) and 204,060 are false positives.

| Stratum | Images | Macro Dice | Macro Precision | Macro Recall | Global area error |
|---|---:|---:|---:|---:|---:|
| 0 | 38 | 74.70% | 66.32% | 92.61% | +56.00% |
| 1 | 37 | 81.65% | 80.96% | 85.56% | +15.45% |
| 2 | 38 | 77.42% | 86.96% | 73.67% | -11.89% |
| 3 | 37 | 70.23% | 95.67% | 60.25% | -42.99% |

Small lesions tend to be overestimated and large lesions underestimated. The 16 selected figures illustrate boundary errors, missed regions and false positives on surrounding tissue; they are not a representative sample. SegFormer exceeds U-Net by 1.11 percentage points in validation Macro Dice but trails DeepLabV3+ by 5.02 points. These single-run results do not establish statistical superiority or external generalization. GPU latencies are not directly comparable with baseline CPU timings.

Results are available in `results/segformer_bce_dice/` (configuration, history, three evaluation CSVs and five analysis reports), with 16 figures in `figures/segformer_bce_dice/val/`. Harmonized test benchmarking is complete (Section 10.11); robustness results are reported in Section 10.12.


### 10.11. Harmonized Comparative Benchmark

All five methods are evaluated on the same 150 validation and 150 test images at 256 x 256 pixels, with identical reference masks. Classical configurations are selected on validation data; neural models use their best validation checkpoints and a threshold of 0.5. Macro Dice is the primary ranking criterion. These results supersede preliminary native-resolution comparisons for the final ranking.

| Model | Macro Dice (val) | Macro Dice (test) | Micro Dice (test) | Macro IoU (test) | Precision (macro) | Recall (macro) | Dice std |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepLabV3+ | 81.02% | 77.79% | 79.28% | 67.41% | 77.77% | 85.80% | 20.35% |
| SegFormer | 76.00% | 75.51% | 73.62% | 63.88% | 82.11% | 76.96% | 18.79% |
| U-Net | 74.89% | 71.25% | 74.43% | 60.77% | 78.78% | 72.39% | 26.51% |
| Otsu | 35.88% | 35.29% | 37.53% | 24.14% | 25.89% | 89.35% | 22.81% |
| K-means | 34.43% | 33.32% | 36.03% | 22.46% | 22.98% | 96.09% | 21.95% |

DeepLabV3+ ranks first, exceeding SegFormer by 2.28 Dice percentage points and U-Net by 6.54 points. SegFormer achieves the highest macro precision and lowest Dice dispersion. High baseline recall comes with low precision, indicating many false positives.

![Macro Dice](figures/benchmark/test_macro_dice.png)

![Macro IoU](figures/benchmark/test_macro_iou.png)

![Precision / Recall](figures/benchmark/test_precision_recall.png)

![Dice distributions](figures/benchmark/test_dice_distributions.png)

#### Validation-to-test gap

| Model | Delta Macro Dice (pp) |
|---|---:|
| DeepLabV3+ | -3.22 |
| SegFormer | -0.49 |
| U-Net | -3.64 |
| Otsu | -0.59 |
| K-means | -1.11 |

SegFormer exhibits the smallest observed gap. This does not establish better external generalization or robustness to perturbations.

![Validation / test](figures/benchmark/validation_test_dice.png)

#### Test size-stratified analysis

| Model | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| DeepLabV3+ | 67.06% | 76.56% | 84.53% | 82.91% |
| SegFormer | 68.46% | 84.15% | 78.60% | 70.74% |
| U-Net | 56.89% | 78.34% | 80.92% | 68.74% |
| Otsu | 12.11% | 24.73% | 38.47% | 65.31% |
| K-means | 10.92% | 23.10% | 35.62% | 63.13% |

SegFormer leads strata 0 and 1; DeepLabV3+ leads strata 2 and 3. Strata represent foreground pixel proportion rather than physical size. These observations do not isolate causal architectural effects.

![Strata](figures/benchmark/test_stratum_comparison.png)

#### Computational efficiency

| Model | Device | Latency (ms) | Estimated images/s |
|---|---|---:|---:|
| Otsu | CPU | 0.269 | 3718.62 |
| K-means | CPU | 29.614 | 33.77 |
| U-Net | CUDA | 7.177 | 139.34 |
| SegFormer | CUDA | 9.437 | 105.97 |
| DeepLabV3+ | CUDA | 16.236 | 61.59 |

U-Net is the fastest GPU model; SegFormer provides an intermediate quality-latency trade-off. Throughput is estimated from reciprocal mean latency, not measured end to end. Latency rankings are device-specific.

![Latency](figures/benchmark/test_inference_latency.png)

![Quality / latency](figures/benchmark/test_quality_latency.png)

#### Validation and artifacts

Checks validated 10 method-split combinations, 1,500 per-image rows, 12,000 individual metric comparisons and 98,304,000 pixel evaluations (pixels repeated across methods). Cross-model consistency, stratum coverage and weighted reconstruction of Macro Dice passed. All 54 benchmark-specific tests passed; the intermediate full suite contained 1,490 tests with 6 skipped. The final Section 11 count is reported below.

Six validated CSVs in `results/benchmark/`:

| CSV | Rows |
|---|---:|
| `benchmark_summary.csv` | 10 |
| `benchmark_per_image.csv` | 1500 |
| `model_rankings.csv` | 10 |
| `generalization_comparison.csv` | 5 |
| `stratum_comparison.csv` | 40 |
| `efficiency_comparison.csv` | 10 |

All eight PNG figures also passed artifact integrity checks. Robustness is reported in Section 10.12; multi-seed repetitions and external validation remain pending.

At the Section 11 milestone, the local regression suite discovered 1,544 tests: 1,538 passed, 6 skipped, with no failures or errors.
Execution time was 136.694 seconds. All 54 benchmark-specific tests passed.

### 10.12. Robustness Evaluation

All five methods were evaluated on the 150 held-out test images at 256 x 256 pixels using four corruptions (Gaussian noise, Gaussian blur, reduced brightness and reduced contrast), each at three severity levels. Reference masks remain unchanged and validation-selected checkpoints are reused without retraining. The random seed is 42.

The protocol covers 60 method-corruption-severity combinations and 9,000 corrupted-image predictions. All integrity checks passed.

#### Overall results

| Method | Clean Dice | Mean corrupted Dice | Severe mean Dice | Drop (pp) | Retention |
|---|---:|---:|---:|---:|---:|
| DeepLabV3+ | 77.79% | 73.68% | 68.27% | 4.11 | 94.72% |
| SegFormer | 75.51% | 73.00% | 70.41% | 2.51 | 96.68% |
| U-Net | 71.25% | 56.49% | 35.59% | 14.76 | 79.28% |
| Otsu | 35.29% | 35.21% | 35.14% | 0.08 | 99.78% |
| K-means | 33.32% | 33.51% | 33.79% | -0.19 | 100.57% |

DeepLabV3+ achieves the highest absolute mean quality (73.68%), while SegFormer retains the most Dice among neural models (96.68%). Retention is the ratio of mean corrupted Dice to clean Dice. Classical baseline stability does not compensate for low absolute quality; the slight K-means improvement does not demonstrate a general benefit of corruption.

#### Results by corruption

| Method | Noise | Blur | Brightness | Contrast |
|---|---:|---:|---:|---:|
| DeepLabV3+ | 74.66% | 76.22% | 70.69% | 73.16% |
| SegFormer | 73.73% | 73.83% | 72.94% | 71.51% |
| U-Net | 65.21% | 51.86% | 48.56% | 60.33% |
| Otsu | 35.03% | 35.21% | 35.31% | 35.29% |
| K-means | 33.14% | 33.37% | 33.79% | 33.75% |

#### Results by severity

| Method | Mild | Moderate | Severe |
|---|---:|---:|---:|
| DeepLabV3+ | 77.39% | 75.39% | 68.27% |
| SegFormer | 74.86% | 73.74% | 70.41% |
| U-Net | 70.41% | 63.48% | 35.59% |
| Otsu | 35.25% | 35.24% | 35.14% |
| K-means | 33.33% | 33.42% | 33.79% |

SegFormer exceeds DeepLabV3+ by 2.14 percentage points under severe corruptions. U-Net loses 35.67 points relative to clean images. Multiscale and attention mechanisms are possible explanations, not demonstrated causal effects.

#### Artifacts and validation

`results/robustness/comparison/`

| CSV | Rows |
|---|---:|
| `robustness_per_image.csv` | 9000 |
| `robustness_summary.csv` | 60 |
| `robustness_ranking.csv` | 5 |
| `corruption_comparison.csv` | 20 |
| `severity_comparison.csv` | 15 |

![corruption curves](figures/robustness/corruption_curves.png)

![mean robustness comparison](figures/robustness/mean_robustness_comparison.png)

![quality retention tradeoff](figures/robustness/quality_retention_tradeoff.png)

![robustness heatmap](figures/robustness/robustness_heatmap.png)

![severe corruption comparison](figures/robustness/severe_corruption_comparison.png)

![severity curves](figures/robustness/severity_curves.png)

All 17 consolidation tests passed in 1.912 s. The full suite discovered 1,661 tests: 1,655 passed, 6 skipped, no failures (71.239 s).

#### Scientific synthesis

DeepLabV3+ maximizes clean and mean corrupted Dice; SegFormer offers a quality-latency trade-off and the highest quality under severe corruptions; U-Net remains the fastest neural model on the measured GPU. Results do not establish statistical superiority or clinical validity.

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
- U-Net, DeepLabV3+ and SegFormer results each rely on a single training run; variability across seeds remains to be measured.
- Stratum analyses are descriptive; the final benchmark harmonizes resolution, but CPU and GPU latencies are not directly comparable.
- External validation has not yet been performed.

- Synthetic corruptions do not cover the full variability of clinical acquisitions.
- Robustness averages weight the studied conditions equally; no clinical frequency is assumed.
- Isolating architectural effects requires ablations and independent repetitions.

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

Core experimental pipeline complete.

Current milestone: Section 12 experiments completed and documented.

Section 13: optional experiments deferred.

Next milestone: Section 14, scientific synthesis and project finalization.
