# Stereo Matching — Siamese ResNet18

Advanced Deep Learning project implementing stereo image matching using a **Siamese Network** built on **ResNet18**. Given a left/right stereo image pair from the KITTI 2015 dataset, the model classifies patch pairs as **good match** (correct disparity offset) or **bad match** (incorrect offset) — a foundational step toward full disparity map estimation.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Notebook Walkthrough](#notebook-walkthrough)
- [Setup & Usage](#setup--usage)
- [Training Configuration](#training-configuration)
- [Results & Visualization](#results--visualization)
- [Extending to Full Disparity Maps](#extending-to-full-disparity-maps)
- [References](#references)

---

## Overview

Stereo matching estimates the **disparity** (horizontal pixel offset) between corresponding points in a left/right image pair, which can then be converted to depth. This project frames the problem as **binary patch similarity classification**:

- **Label 1 (Good Match):** A left patch and the right patch at the correct disparity offset — they show the same real-world point.
- **Label 0 (Bad Match):** A left patch and the right patch at a wrong disparity offset — they show different points.

The model learns a shared embedding for both patches and predicts whether they correspond.

---

## Architecture

```
Left Patch (3×64×64)         Right Patch (3×64×64)
       │                              │
       └──────────┐   ┌───────────────┘
             ResNet18 Backbone (shared weights)
             [ImageNet pretrained, FC removed]
                  │                   │
         AdaptiveAvgPool2d(1)   AdaptiveAvgPool2d(1)
                  │                   │
             (B, 512)            (B, 512)
                  └────── concat ─────┘
                           │
                       (B, 1024)
                           │
                    Linear(1024 → 256)
                         ReLU
                       Dropout(0.3)
                    Linear(256 → 1)
                           │
                      Raw Logit (B, 1)
```

**Key design decisions:**

| Component | Choice | Reason |
|---|---|---|
| Backbone | ResNet18 (ImageNet) | Strong pretrained features, lightweight |
| Weight sharing | `forward_one()` called twice on the same module | Guarantees identical weights for both branches |
| Final layers removed | `children()[:-2]` — strips AvgPool + FC | Preserves spatial feature maps before pooling |
| Loss | `BCEWithLogitsLoss` | Numerically stable (no explicit sigmoid needed) |
| Optimizer | AdamW | Weight decay decoupled from gradient update |
| Scheduler | CosineAnnealingLR | Smooth LR decay over training |

---

## Dataset

**KITTI Stereo 2015** — 200 real-world driving scenes with:
- `image_2/` — Left camera RGB images
- `image_3/` — Right camera RGB images
- `disp_occ_0/` — Ground truth disparity maps (uint16 PNG; divide by 256.0 for pixel values; zero = invalid)

### How Patches Are Sampled

For each scene, the `KITTIPatchDataset` samples `num_patches_per_scene` patch pairs:

1. A valid center pixel `(cy, cx)` is selected where disparity is non-zero and within `[1, max_disp]`.
2. The **left patch** is cropped at `(cy, cx)` with size `patch_size × patch_size`.
3. For a **positive** sample: the right patch is cropped at `cx − true_disparity`.
4. For a **negative** sample: the right patch is cropped at a wrong disparity, at least 3 pixels away from the true value.
5. Class balance is maintained at **50% positive / 50% negative** per epoch.

**Dataset split:** 90% training / 10% validation (seeded for reproducibility).

---

## Project Structure

```
StereoMatching/
├── stereo_matching.ipynb   # Main Colab notebook (13 cells)
├── proje2.md               # Project specification document
└── README.md               # This file
```

The notebook is self-contained and designed to run on **Google Colab with a T4 GPU**. Model checkpoints are saved to Google Drive.

---

## Notebook Walkthrough

| Cell | Section | Description |
|------|---------|-------------|
| 1 | Installation & Libraries | Installs `torchvision`, `torchinfo`; sets up device (GPU/CPU) |
| 2 | Drive Mount & KITTI Path | Mounts Google Drive; sets `KITTI_ROOT` path; validates directory |
| 3 | `KITTIPatchDataset` | Custom `Dataset` class with patch sampling, valid-pixel masking, and label generation |
| 4 | Sample Visualization | Displays 4 patch pairs with Good/Bad Match labels |
| 5 | DataLoader | Creates train/val splits and `DataLoader` instances |
| 6 | Siamese ResNet18 Model | Defines `SiameseResNet` with shared backbone and classification head |
| 7 | Model Summary | Prints parameter counts and layer shapes via `torchinfo` |
| 8 | Loss / Optimizer / Scheduler | Configures `BCEWithLogitsLoss`, `AdamW`, `CosineAnnealingLR` |
| 9 | Train & Evaluate Functions | `train_epoch()` and `evaluate()` helpers |
| 10 | Training Loop | 20-epoch loop with best-checkpoint saving to Drive |
| 11 | Loss & Accuracy Plots | Side-by-side train/val loss and accuracy curves |
| 12 | Similarity Heatmap | Scans disparity candidates for a reference patch; plots similarity score vs. disparity |
| 13 | Advanced Mode (Theory) | Architecture roadmap for full pixel-wise disparity regression |

---

## Setup & Usage

### Requirements

- Google Account with Google Drive
- Google Colab (free tier is sufficient; T4 GPU recommended)
- KITTI Stereo 2015 dataset

### Step 1 — Download KITTI 2015

1. Go to: `http://www.cvlibs.net/datasets/kitti/eval_scene_flow.php`
2. Download **`data_scene_flow.zip`** (~2 GB) — free registration required.
3. Extract the zip. It contains a `training/` folder.

### Step 2 — Upload to Google Drive

Upload the extracted `training/` folder so your Drive looks like:

```
MyDrive/
└── KITTI2015/
    └── training/
        ├── image_2/        ← 200 left images  (000000_10.png … 000199_10.png)
        ├── image_3/        ← 200 right images
        └── disp_occ_0/     ← 200 disparity maps (uint16 PNG)
```

### Step 3 — Open Notebook in Colab

1. Upload `stereo_matching.ipynb` to Colab (or open from Drive).
2. Enable GPU: `Runtime > Change runtime type > T4 GPU`
3. Run all cells in order (`Runtime > Run all`).

### Step 4 — Verify KITTI Path

Cell 2 sets the dataset root:

```python
KITTI_ROOT = '/content/drive/MyDrive/KITTI2015/training'
```

Change this path if you uploaded to a different Drive location.

---

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 20 |
| Batch size | 32 |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Scheduler | CosineAnnealingLR (T_max=20) |
| Patch size | 64 × 64 |
| Max disparity | 192 px |
| Patches per scene | 50 |
| Total training samples | ~9,000 (200 scenes × 50 × 0.9) |
| Checkpoint path | `/content/drive/MyDrive/stereo_best.pth` |

Input patches are normalized with ImageNet statistics:
- Mean: `[0.485, 0.456, 0.406]`
- Std: `[0.229, 0.224, 0.225]`

---

## Results & Visualization

After training, **Cell 12** generates a similarity score curve for a reference left patch scanned across all disparity candidates on the right image:

- The x-axis shows the tested disparity offset (1 to 192 px).
- The y-axis shows the sigmoid similarity score (0 = bad match, 1 = good match).
- A red dashed line marks the ground truth disparity from the KITTI annotation.

A well-trained model produces a sharp peak near the ground truth disparity.

---

## Extending to Full Disparity Maps

Cell 13 outlines the steps to upgrade from patch classification to **dense per-pixel disparity regression**:

1. **Dataset**: Return full image tensors instead of crops.
2. **Backbone**: Cut at `layer3` output → `[B, 256, H/8, W/8]` feature maps.
3. **Cost Volume**: For each disparity candidate `d`, compute left/right feature difference.
4. **Aggregation**: Smooth with 3D convolutions.
5. **Upsample**: `F.interpolate(..., scale_factor=8, mode='bilinear')` to recover full resolution.
6. **Loss**: Masked `SmoothL1Loss` over valid (non-zero) disparity pixels.
7. **Metrics**: End-Point Error (EPE), 3-pixel error rate.

**Reference architectures:** PSMNet · GwcNet · RAFT-Stereo

---

## References

- A. Geiger et al., "Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite," CVPR 2012.
- J.-R. Chang & Y.-S. Chen, "Pyramid Stereo Matching Network," CVPR 2018. *(PSMNet)*
- X. Guo et al., "Group-wise Correlation Stereo Network," CVPR 2019. *(GwcNet)*
- L. Lipson et al., "RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo Matching," 3DV 2021.
- He et al., "Deep Residual Learning for Image Recognition," CVPR 2016. *(ResNet)*
