# Stereo Matching — Siamese ResNet18

A small experiment for stereo image matching. Given a left/right image pair from the KITTI 2015 dataset, the model classifies patch pairs as a correct or incorrect disparity match.

## How it works

Both patches pass through the same ResNet18 backbone (shared weights). The two 512-dim vectors are concatenated and fed into a small MLP for binary classification. BCEWithLogitsLoss + AdamW + CosineAnnealingLR.

For each scene, a valid pixel is picked, the left patch is cropped there, and the right patch is cropped at the true disparity (positive sample). Negative samples use a wrong offset, at least 3 pixels away from the truth.

```
Left Patch (3×64×64)    Right Patch (3×64×64)
        |                        |
        +-------- ResNet18 ------+   (shared weights)
                 |           |
            (B, 512)     (B, 512)
                 +--- concat ---+
                      |
               Linear(1024→256)
                  ReLU + Dropout(0.3)
               Linear(256→1)
```

## Setup

Runs on Google Colab. Download KITTI 2015 and upload to Drive:

```
MyDrive/KITTI2015/training/
├── image_2/      ← left images
├── image_3/      ← right images
└── disp_occ_0/   ← disparity maps
```

Open `stereo_matching.ipynb` in Colab and run cells in order. Update `KITTI_ROOT` in Cell 2 to match your Drive path. T4 GPU recommended.

## Hyperparameters

| | |
|---|---|
| Epochs | 20 |
| Batch size | 32 |
| Learning rate | 1e-4 |
| Patch size | 64×64 |
| Max disparity | 192 px |
| Patches/scene | 50 |

## References

- Geiger et al., *KITTI Vision Benchmark Suite*, CVPR 2012
- Chang & Chen, *PSMNet*, CVPR 2018
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016
