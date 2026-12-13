# 🫁 Multi-Class Segmentation of COVID-19 CT Scans

![Python](https://img.shields.io/badge/Python-3-blue?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-ee4c2c?style=flat-square)
![Platform](https://img.shields.io/badge/platform-Kaggle%20GPU-20beff?style=flat-square)
![Status](https://img.shields.io/badge/status-exploratory%20study-yellow?style=flat-square)

> **One-liner:** Segmentation of background, ground-glass opacity (GGO) and consolidation in chest CT, comparing an Attention U-Net baseline with a PSGR + ASPP extension.

---

## 📌 Table of Contents

- [The Problem](#-the-problem)
- [Our Solution & Purpose](#-our-solution--purpose)
- [Baseline vs PSGR](#-baseline-vs-psgr)
- [Tech Stack](#-tech-stack)
- [Dataset](#-dataset)
- [System Flow](#-system-flow)
- [File Structure](#-file-structure)
- [Prerequisites](#-prerequisites)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Pretrained Weights](#-pretrained-weights)
- [Configuration](#-configuration)
- [Results](#-results)
- [Related Work](#-related-work)
- [Contribution Guidelines](#-contribution-guidelines)
- [Known Limitations & Roadmap](#-known-limitations--roadmap)
- [License](#-license)

---

## 🚨 The Problem

GGO and consolidation are key CT findings in COVID-19. Marking them by hand is slow and varies between readers, and automating it is hard because consolidation makes up only about 1.2% of within-lung voxels.

**Key pain points:**
- Severe class imbalance
- Diffuse, ambiguous GGO boundaries
- Few annotated CT slices

---

## 🎯 Our Solution & Purpose

This project is a research study of three-class CT segmentation. It addresses the problem with:

1. **Class weighting and balanced sampling** so consolidation appears in every batch
2. **A combined Dice and cross-entropy loss** with deep supervision
3. **A PSGR + ASPP extension** to test whether graph reasoning and multi-scale context help

It is not a clinical tool and has not been clinically validated.

---

## ⚖️ Baseline vs PSGR

| Component | Baseline | PSGR + ASPP |
|---|:---:|:---:|
| ResNet34 Attention U-Net | ✅ | ✅ |
| Deep supervision | ✅ | ✅ |
| Sparse graph reasoning at bottleneck | ❌ | ✅ |
| ASPP | ❌ | ✅ |
| Coarse supervision loss | ❌ | ✅ |

> 💡 **The bottom line:** PSGR + ASPP scored higher on slice-level Dice but worse on Macro-F1 and boundary distances. Neither model is clearly better.

**Baseline.** Attention U-Net with an ImageNet-pretrained ResNet34 encoder, five decoder stages, single-channel spatial attention gates on the skip connections, and deep supervision at two decoder stages.

**PSGR + ASPP.** The baseline with:

- **Pixel-wise Sparse Graph Reasoning** at the 16×16 bottleneck. A coarse head ranks nodes by the margin between their top two class probabilities; the least certain 1% (about 2 of 256) are updated from similar certain nodes. A residual 1×1 projection is applied to the whole feature map.
- **ASPP** after the first decoder stage, with five branches: 1×1 convolution, 3×3 convolutions at dilation 1, 3 and 6, and global average pooling.
- **A coarse supervision loss** on the PSGR head.

The attention gates also use narrower intermediate channels than in the baseline. The PSGR model has about 28.2 M parameters.

### Baseline architecture

```mermaid
flowchart TD
    X["CT slice, 1 x 512 x 512"] --> E1["e1: 64 ch"]
    E1 --> E2["e2: 64 ch"] --> E3["e3: 128 ch"] --> E4["e4: 256 ch"] --> BN["Bottleneck: 512 ch, 16 x 16"]
    BN --> D5["d5: 256 ch"]
    D5 --> D4["d4: 128 ch"]
    D4 --> D3["d3: 64 ch"] --> D2["d2: 64 ch"] --> D1["d1: 32 ch"] --> O["Output: 3 classes"]
    E4 -. attention gate .-> D5
    E3 -. attention gate .-> D4
    E2 -. attention gate .-> D3
    E1 -. attention gate .-> D2
    D3 -. auxiliary loss .-> S3["Aux head d3"]
    D2 -. auxiliary loss .-> S2["Aux head d2"]
```

### PSGR + ASPP architecture

```mermaid
flowchart TD
    X["CT slice, 1 x 512 x 512"] --> E1["e1: 64 ch"]
    E1 --> E2["e2: 64 ch"] --> E3["e3: 128 ch"] --> E4["e4: 256 ch"] --> BN["Bottleneck: 512 ch, 16 x 16"]
    BN --> P["PSGR"]
    P --> D5["d5: 256 ch"]
    D5 --> A["ASPP: 5 branches"]
    A --> D4["d4: 128 ch"]
    P -. coarse logits .-> C["Coarse loss"]
    D4 --> D3["d3: 64 ch"] --> D2["d2: 64 ch"] --> D1["d1: 32 ch"] --> O["Output: 3 classes"]
    E4 -. attention gate .-> D5
    E3 -. attention gate .-> D4
    E2 -. attention gate .-> D3
    E1 -. attention gate .-> D2
    D3 -. auxiliary loss .-> S3["Aux head d3"]
    D2 -. auxiliary loss .-> S2["Aux head d2"]
```

---

## 🛠 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Language |
| PyTorch | Models and training |
| segmentation-models-pytorch | ResNet34 encoder |
| Albumentations | Augmentation |
| NumPy, SciPy | Data handling and surface distances |
| scikit-learn | Macro-F1 |
| Matplotlib | Plots |
| Kaggle | GPU runtime and dataset hosting |

---

## 🗂 Dataset

Two public sources, combined into 525 axial slices:

- **LongCIU**: 90 slices from 9 subjects with Long COVID, consensus (STAPLE) labels from three annotators ([paper](https://doi.org/10.1038/s41597-025-04709-2))
- **MedSeg Dataset 2**: 9 CT volumes of COVID-19 patients ([figshare](https://doi.org/10.6084/m9.figshare.13521509.v2))

Prepared data used by the notebooks: [kaggle.com/datasets/mnaditya/lungcovid](https://www.kaggle.com/datasets/mnaditya/lungcovid). Please follow the license terms of the original datasets.

**Preprocessing:** HU values clipped to [-1024, 600] and scaled to [0, 1]; resized to 512×512 (bilinear for images, nearest-neighbour for masks); MedSeg volumes subsampled at about one slice per 6 mm. The preprocessing code is not included in this repository.

**Patient-disjoint split** (LC = LongCIU subject, M2 = MedSeg volume):

| Split | Sources | Slices |
|---|---|---|
| Train | LC-S2 to S8; M2-V1, 2, 3, 6, 7, 8, 9 | 400 |
| Validation | LC-S1; M2-V4 | 49 |
| Test | LC-S9; M2-V5 | 76 |

---

## 🔄 System Flow

```mermaid
flowchart LR
    A[LongCIU + MedSeg-2] --> B[HU windowing and resize]
    B --> C[Patient-disjoint split]
    C --> D[Balanced sampling and augmentation]
    D --> E1[Baseline]
    D --> E2[PSGR + ASPP]
    E1 --> F[Best checkpoint by validation HM-Dice]
    E2 --> F
    F --> G[Test evaluation]
```

---

## 📁 File Structure

```
covid-ct-multiclass-segmentation/
├── README.md
└── notebooks/
    ├── 01_baseline.ipynb            # Train and evaluate the baseline
    ├── 02_psgr.ipynb                # Train and evaluate PSGR + ASPP
    └── 03_per_class_metrics.ipynb   # Per-class metrics for both checkpoints
```

---

## 🧰 Prerequisites

- A Kaggle account, or a local machine with Python 3 and a CUDA GPU
- Access to the dataset linked above

The notebooks were written for Kaggle. Exact package versions were not recorded.

---

## 🚀 Installation & Setup

```bash
git clone https://github.com/MNADITYA05/covid-ct-multiclass-segmentation.git
cd covid-ct-multiclass-segmentation
pip install torch segmentation-models-pytorch albumentations numpy scipy scikit-learn matplotlib
```

On Kaggle, upload a notebook, attach the dataset and enable a GPU.

---

## 💡 Usage

1. Run `01_baseline.ipynb` and `02_psgr.ipynb` to train, or download the [pretrained weights](#-pretrained-weights).
2. In `03_per_class_metrics.ipynb`, set `CKPT_BASE` and `CKPT_PSGR` to those checkpoints and run it.

---

## 📦 Pretrained Weights

Trained checkpoints (PyTorch `state_dict`) are attached to the [v1.0.0 release](https://github.com/MNADITYA05/covid-ct-multiclass-segmentation/releases/tag/v1.0.0).

| Model | File |
|---|---|
| Baseline | [best_attention_unet_baseline.pt](https://github.com/MNADITYA05/covid-ct-multiclass-segmentation/releases/download/v1.0.0/best_attention_unet_baseline.pt) |
| PSGR + ASPP | [best_attention_unet_psgr.pt](https://github.com/MNADITYA05/covid-ct-multiclass-segmentation/releases/download/v1.0.0/best_attention_unet_psgr.pt) |

```bash
mkdir -p weights
wget -P weights https://github.com/MNADITYA05/covid-ct-multiclass-segmentation/releases/download/v1.0.0/best_attention_unet_baseline.pt
wget -P weights https://github.com/MNADITYA05/covid-ct-multiclass-segmentation/releases/download/v1.0.0/best_attention_unet_psgr.pt
```

To evaluate without retraining, set these in `03_per_class_metrics.ipynb` and run it:

```python
CKPT_BASE = 'weights/best_attention_unet_baseline.pt'
CKPT_PSGR = 'weights/best_attention_unet_psgr.pt'
```

On Kaggle, upload the two files as a dataset (or download them with internet access enabled) and point the paths there.

---

## ⚙️ Configuration

Set `DATA_ROOT` in each notebook to the dataset path. There are no environment variables to configure.

| Setting | Value |
|---|---|
| Loss | Weighted cross-entropy + per-class soft Dice (GGO, consolidation) with inverse-squared-volume terms, averaged over the two classes |
| Class weights (BG, GGO, Con) | 0.033, 0.228, 2.739 |
| Sampling | Batch of 8: 4 slices with consolidation, 4 without |
| Optimiser | AdamW, weight decay 1e-4 |
| Schedule | OneCycle, max LR 3e-4, 10% warm-up, cosine annealing |
| Epochs | 100 |
| Dropout | 0.35 in decoder blocks |
| Augmentation | Horizontal flip, shift/scale/rotate, elastic transform, grid distortion |
| Other | Mixed precision, gradient clipping at 1.0, seed 42 |
| Checkpoint | Best harmonic mean of validation GGO and consolidation Dice |
| Deep supervision weights | Main 0.625, d3 0.25, d2 0.125, coarse 0.3125 (PSGR only) |

---

## 📊 Results

### Test set

| Model | Dice GGO | IoU GGO | Dice Con | IoU Con |
|---|---|---|---|---|
| Baseline | 0.5361 | 0.4349 | 0.6763 | 0.6230 |
| + PSGR + ASPP | **0.6695** | **0.5705** | **0.7336** | **0.6834** |

| Model | Accuracy | Macro-F1 | Sens. Con | HD95 Con (px) | ASSD Con (px) |
|---|---|---|---|---|---|
| Baseline | 0.9899 | **0.7380** | **0.8380** | **60.16** | **13.33** |
| + PSGR + ASPP | **0.9902** | 0.7282 | 0.7875 | 63.51 | 20.03 |

Dice, IoU and sensitivity are means over slices. A slice where the class is absent from both the ground truth and the prediction scores 1.0, and sensitivity is 1.0 on any slice without true consolidation. HD95 and ASSD are computed only where both masks are non-empty. Macro-F1 and accuracy are pooled over all pixels. Bold marks the higher value of the two on this split, not a statistically tested difference.

### Validation

| Model | Best HM-Dice |
|---|---|
| Baseline | 0.6635 |
| + PSGR + ASPP | 0.6787 |

---

## 📚 Related Work

Published results on LongCIU, where these methods had not been trained on it (slice-wise Dice, mean ± std), from the [MEDPSeg paper](https://arxiv.org/abs/2312.02365):

| Method | GGO | Consolidation |
|---|---|---|
| AttUNet | 0.40 ± 0.21 | 0.23 ± 0.27 |
| P-AttUNet | 0.62 ± 0.15 | 0.40 ± 0.37 |
| MEDPSeg | 0.57 ± 0.18 | 0.42 ± 0.40 |

**These are not comparable with the results above.** They cover all of LongCIU, while the test set here is one LongCIU subject plus one MedSeg volume, and the training data and metric conventions differ. No ranking is implied.

---

## 🤝 Contribution Guidelines

Open an issue to discuss a change, then fork, branch and submit a pull request. For result changes, include the seed, split and metric definition.

---

## 🛤 Known Limitations & Roadmap

### Current Limitations

- The test set is **two patients**, with a single seed.
- The validation gain (0.015) is small compared with the test GGO gain (0.13).
- **No ablation**: PSGR, ASPP, the coarse loss and the attention-gate widths changed together, so no gain can be attributed to PSGR alone.
- Slice-level averaging with empty slices scored as 1.0 can raise Dice and sensitivity.
- Macro-F1, HD95 and ASSD are worse with PSGR + ASPP.
- Preprocessing and split-generation code is not included.

### Roadmap

| Status | Milestone |
|:---:|---|
| ✅ Done | Baseline and PSGR + ASPP experiments |
| 📋 Planned | Pooled and positive-slice-only metrics |
| 📋 Planned | Ablation of PSGR and ASPP |
| 📋 Planned | Multiple seeds and leave-one-subject-out cross-validation |
| 📋 Planned | Release preprocessing code |

---

## 📄 License

The code in this repository is released under the [MIT License](./LICENSE). The datasets keep their own license terms and are not covered by it.

---

## 🙏 Acknowledgements

Carried out for the internship programme of the IEEE Engineering in Medicine and Biology Society Student Branch Chapter, IIT Kharagpur (August to November 2026).

**Author:** M N Aditya, SRM Institute of Science and Technology, Kattankulathur

## 🔖 References

1. Oktay et al. *Attention U-Net: Learning Where to Look for the Pancreas.* 2018.
2. Jia et al. *A convolutional neural network with pixel-wise sparse graph reasoning for COVID-19 lesion segmentation in CT images.* Computers in Biology and Medicine, 2023.
3. Chen et al. *DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs.* IEEE TPAMI, 2018.
4. Carmo et al. *Manual segmentation of opacities and consolidations on CT of long COVID patients from multiple annotators.* Scientific Data, 2025.
5. Carmo et al. *MEDPSeg: Hierarchical polymorphic multitask learning.* arXiv:2312.02365.
