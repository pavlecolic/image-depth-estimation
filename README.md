# Monocular depth estimation

This bachelor's thesis studies how to predict metric depth from a single RGB image, using NYU Depth V2 for indoor scenes and KITTI for driving scenes. The NYU experiments compare two ways to penalize depth errors while preserving object boundaries. The KITTI pipeline addresses a different supervision problem: the camera captures the whole scene, but depth measurements cover only part of the image.

## Model and training objective

The architecture and loss are adapted from **DenseDepth** ([Alhashim & Wonka, 2018](https://arxiv.org/abs/1812.11941)), and the decoder follows the [official DenseDepth PyTorch implementation](https://github.com/ialhashim/DenseDepth). This project differs in three ways: the network regresses metric depth in meters instead of DenseDepth's normalized inverse depth, the pixelwise term can be replaced with BerHu, and the model is trained and evaluated on KITTI using interpolated sparse depth.

A pretrained DenseNet-169 encoder extracts features at multiple resolutions. Four decoder stages progressively upsample those features, concatenate them with earlier encoder features through skip connections, and refine them with convolutions. A final convolution predicts one depth value per output pixel. [Model implementation](src/depth_estimation/models/densenet.py)

$$
\mathcal{L}(y,\hat y) = 0.1\,\mathcal{L}_{\mathrm{depth}} + \mathcal{L}_{\mathrm{grad}} + \mathcal{L}_{\mathrm{SSIM}}
$$

The **depth term** penalizes per-pixel prediction errors. The term weights are DenseDepth's, including the 0.1 weight on the depth term. The **gradient term** compares horizontal and vertical depth differences, penalizing blurred or misplaced boundaries. The **SSIM term** compares local structure in the target and predicted maps using an 11 × 11 Gaussian window and scales the penalty as $(1-\mathrm{SSIM})/2$. [Loss implementation](src/depth_estimation/training/losses.py)

## NYU Depth V2 · Indoor scenes

The Kaggle distribution used here is the preprocessed subset of NYU Depth V2 ([Silberman et al., 2012](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)) released with DenseDepth. It contains **50,688 training pairs** and **654 test pairs** at **640 × 480**. The three views below show the same bedroom.

| RGB input | Encoded depth | Colorized depth |
|---|---|---|
| ![Bedroom RGB frame](docs/assets/nyu/nyu-bedroom-rgb.png) | ![Grayscale depth map of the same room](docs/assets/nyu/nyu-bedroom-depth-grayscale.png) | ![Colorized bedroom depth map](docs/assets/nyu/nyu-bedroom-depth-color.png) |

The color bar gives the distance in meters, with nearer surfaces in red and farther surfaces in blue.

![Ground-truth bedroom depth with a metric color scale](docs/assets/nyu/nyu-bedroom-depth-meters.png)

### Depth preprocessing

The loader resizes the depth target to **320 × 240**. For training, it maps each 8-bit grayscale value $v$ to $d = 0.4 + (v/255)(10.0-0.4)$ meters. Adjacent codes are about **3.76 cm** apart. With rounding to the nearest level, the maximum quantization error within that range is $9.6/(2 \times 255)$ meters, or **1.88 cm**. The same absolute error represents a larger fraction of the distance for nearby objects. The test maps store depth in millimeters and are divided by 1,000. They are resized to the same 320 × 240 output resolution with Pillow's default bicubic filter, and test metrics follow the masking and per-frame averaging described under [Evaluation](#evaluation). [NYU loader](src/depth_estimation/data/nyu.py)

### Training augmentation

| Original | Horizontal flip | RGB channel permutation |
|---|---|---|
| ![Original bedroom with bed on the left](docs/assets/nyu/nyu-augmentation-original.png) | ![Mirrored bedroom with bed on the right](docs/assets/nyu/nyu-augmentation-horizontal-flip.png) | ![Bedroom with different hues and the same layout](docs/assets/nyu/nyu-augmentation-channel-permutation.png) |

In the reported experiments, **horizontal flips** were applied with probability **0.5** to both the image and target. Mirroring varies object placement while preserving depth alignment and the usual floor-to-ceiling orientation. **RGB channel permutation** was applied with probability **0.25** to the image alone. It varies hue more directly than a brightness adjustment while preserving edges and distances. The loader defaults to the same **0.25**, set by `channel_permutation_p` in [configs/default.ini](configs/default.ini).

### L1 and BerHu experiments

| NYU experiment | Pixelwise depth penalty | Minimum learning rate |
|---|---|---|
| 1 | L1 (absolute error) | $10^{-6}$ |
| 2 | BerHu (reverse Huber) | $10^{-5}$ |

For a depth residual $e=\hat y-y$, BerHu ([Laina et al., 2016](https://arxiv.org/abs/1606.00373)) retains the absolute error for small residuals and applies a quadratic penalty to larger ones. The implementation sets $c$ to 20% of the largest absolute residual in the batch, with a floor of $10^{-6}$.

$$
\mathcal{L}_{\mathrm{BerHu}}(e)=
\begin{cases}
|e| & |e|\le c \\
(e^2+c^2)/(2c) & |e|>c
\end{cases}
$$

![NYU experiments by epoch. Five panels show the learning rate, depth loss, gradient loss, SSIM loss, and total training loss for L1 and BerHu.](docs/assets/nyu/nyu-training-curves-en.png)

The L1 run has an early spike in all three loss components. The BerHu run declines more smoothly and ends with lower gradient and SSIM losses. These shared components are the clearest comparison because the runs use different pixelwise penalties. Both the penalty and learning-rate schedule changed, so the curves alone cannot isolate the effect of BerHu or establish a difference in test accuracy.

Both configurations can be trained and evaluated from the project folder, the one that contains `configs/`:

```bash
# Experiment I · L1
python -m depth_estimation.training.train --dataset nyu --depth-loss l1 --min-lr 1e-6 --model-dir models_nyu_l1
# Experiment II · BerHu
python -m depth_estimation.training.train --dataset nyu --depth-loss berhu --min-lr 1e-5 --model-dir models_nyu_berhu
# Test-set metrics on the 654 NYU test frames
python -m depth_estimation.evaluation.metrics --dataset nyu --checkpoint models_nyu_berhu/checkpoint_epoch_14.pth.tar
```

The NYU zip path comes from `nyu_dataset_dir` in [configs/default.ini](configs/default.ini) and can be overridden with `--nyu-zip`.

### NYU quantitative results

| Experiment | δ₁ ↑ | δ₂ ↑ | δ₃ ↑ | REL ↓ | RMSE (m) ↓ | log₁₀ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| I · L1 | 0.727 | 0.936 | **0.986** | 0.198 | 0.536 | 0.075 |
| II · BerHu | **0.733** | **0.938** | 0.985 | 0.198 | **0.533** | 0.075 |

Experiment II increased δ₁ accuracy from 72.7% to 73.3% and reduced RMSE by 0.003 m. Experiment I scored slightly higher on δ₃. REL and log₁₀ error were tied at the reported precision.

### NYU qualitative results

In the office example, the prediction places the desk in front of the doorway and captures the deeper room beyond it. The desk outline is visible, while smaller objects on the shelf blend together. Read each depth map against its own scale in meters.

| RGB input | Ground-truth depth | Predicted depth |
|---|---|---|
| ![Office desk and doorway](docs/assets/nyu/office-rgb.png) | ![Measured depth of the office scene](docs/assets/nyu/office-reference.png) | ![Predicted depth of the office scene](docs/assets/nyu/office-prediction.png) |

| Signed depth error (ground truth minus prediction) | Absolute depth error |
|---|---|
| ![Signed depth residuals across the desk and doorway](docs/assets/nyu/office-signed-error.png) | ![Magnitude of the depth residuals in meters](docs/assets/nyu/office-absolute-error.png) |

Blue in the signed map indicates overestimated distance and red indicates underestimated distance. The absolute-error map shows the magnitude of either error. A narrow band at the doorway illustrates how depth errors can concentrate along an object boundary.

**Surface orientation.** In a second scene, the normal maps use color to encode surface orientation. The predicted map captures the tabletop and legs, but smooths much of the variation visible on the rear wall. Yellow in the angular-error map marks larger disagreements.

| Ground-truth surface normals | Predicted surface normals | Angular error |
|---|---|---|
| ![Reference surface orientations in the table scene](docs/assets/nyu/table-reference-normals.png) | ![Predicted surface orientations in the table scene](docs/assets/nyu/table-predicted-normals.png) | ![Angular disagreement between reference and predicted normals](docs/assets/nyu/table-normal-error.png) |

| Structural metric | NYU result | Interpretation |
|---|---:|---|
| Mean structural similarity (mSSIM) ↑ | 0.8167 | Agreement in local depth structure after grayscale normalization |
| Depth-boundary F1 ↑ | 0.351 | Balance of precision and recall for edges detected from depth gradients |
| Mean normal error (MNE) ↓ | 0.721 | Average disagreement in surface orientation |

## KITTI · Outdoor driving scenes

KITTI pairs RGB frames from a moving vehicle with sparse projected depth measurements. Frames are approximately **1,242 × 375** pixels, with dimensions varying by sequence. In this example the camera sees the sky, trees, and roadway, while the depth map contains returns only at sampled locations. Black denotes missing depth.

| Left-camera RGB frame | Sparse ground-truth depth |
|---|---|
| ![Street scene with parked cars](docs/assets/kitti/kitti-street-rgb.png) | ![Sparse depth returns for the same street](docs/assets/kitti/kitti-street-sparse-depth.png) |

The project uses the Kaggle **KITTI: Eigen Split Dataset**. The bundled manifests contain **23,158 training pairs** and **652 test pairs**. All 652 test frames belong to the published 697-frame Eigen test split. With the default 2% validation holdout, the loader assigns **22,695 pairs to training** and **463 to validation**. [Kaggle dataset](https://www.kaggle.com/datasets/awsaf49/kitti-eigen-split-dataset) · [Project manifests](src/depth_estimation/data/kitti/dataloader/filenames) · [Eigen test frame list](https://github.com/nianticlabs/monodepth2/blob/master/splits/eigen/test_files.txt)

### Preparing sparse depth targets

The experiment notes report that **5.8% of pixels** had a measured depth. The loader reads the 16-bit PNG values as fixed-point depth: a stored value of 256 represents one meter, and zero marks a missing measurement. For training, it builds a **Delaunay triangulation** of the measured pixel locations and linearly interpolates depth within each triangle. Pixels outside the convex hull retain a value of zero. Evaluation uses the original sparse depth measurements. [KITTI loader](src/depth_estimation/data/kitti/dataloader/loader.py) · [Interpolation code](src/depth_estimation/data/kitti/dataloader/interpolate.py)

The pipeline resizes a typical **1,242 × 375** RGB frame to **1,280 × 384**, making both dimensions divisible by the encoder's downsampling factor of 32. Training depth targets are **640 × 192**. Augmentation applies horizontal flips to the paired images and depth maps, plus brightness, contrast, and saturation changes to the RGB image.

### KITTI experiment results

| δ₁ ↑ | δ₂ ↑ | δ₃ ↑ | REL ↓ | RMSE (m) ↓ | log₁₀ ↓ | mSSIM ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.915 | 0.979 | 0.991 | 0.088 | 3.579 | 0.047 | 0.839 |

Training loss fell from approximately **0.89 to 0.62** over 15 epochs. After a temporary rise around epochs 9–10, the loss reached its lowest plotted value at epoch 14.

![KITTI training loss from epoch 0 through epoch 14](docs/assets/kitti/kitti-training-loss.png)

| RGB frame | Depth visualization |
|---|---|
| ![Tree-lined street with parked cars and a white car in the right foreground](docs/assets/kitti/kitti-results-rgb.png) | ![Depth visualization of the street with a bright region near the distant end of the road](docs/assets/kitti/kitti-results-depth.png) |

## Evaluation

For both datasets, the evaluator computes metrics over pixels where both target and predicted depth are positive, then averages the frame-level scores. Here $y$ denotes ground truth and $\hat y$ the prediction. [Evaluation code](src/depth_estimation/evaluation/metrics.py)

| Metric | Per-frame definition | Better |
|---|---|---|
| Mean absolute relative error (REL) | Mean absolute depth error divided pixelwise by ground-truth depth | Lower |
| Root mean squared error (RMSE) | Square root of the mean squared depth error, in meters | Lower |
| Mean absolute log₁₀ error | Mean absolute difference between the base-10 logarithms of the two depths | Lower |
| Threshold accuracy ($\delta_1,\delta_2,\delta_3$) | Fraction of pixels with $\max(y/\hat y,\hat y/y)<1.25^i$ for $i=1,2,3$ | Higher |

Boundary inspection checks whether sharp depth changes align with foreground objects. Two complementary measures of geometry and structure are **mean cosine distance between surface normals** (lower is better) and **mean structural similarity, mSSIM** (higher is better). The KITTI exporter ranks frames by REL and saves the ten best RGB inputs with their predicted and ground-truth depth arrays. [Top-ten exporter](src/depth_estimation/evaluation/best_cases.py)

## Explore the data

The [dataset exploration notebooks](dataset_exploration) show the NYU depth encoding, KITTI sparse-depth interpolation, and augmented KITTI training samples.

## References

- I. Alhashim and P. Wonka. [High Quality Monocular Depth Estimation via Transfer Learning](https://arxiv.org/abs/1812.11941). arXiv:1812.11941, 2018. Code: [ialhashim/DenseDepth](https://github.com/ialhashim/DenseDepth).
- N. Silberman, D. Hoiem, P. Kohli, and R. Fergus. Indoor Segmentation and Support Inference from RGBD Images. ECCV, 2012.
- A. Geiger, P. Lenz, C. Stiller, and R. Urtasun. Vision meets Robotics: The KITTI Dataset. IJRR, 2013.
- D. Eigen, C. Puhrsch, and R. Fergus. [Depth Map Prediction from a Single Image using a Multi-Scale Deep Network](https://arxiv.org/abs/1406.2283). NeurIPS, 2014.
- I. Laina, C. Rupprecht, V. Belagiannis, F. Tombari, and N. Navab. [Deeper Depth Prediction with Fully Convolutional Residual Networks](https://arxiv.org/abs/1606.00373). 3DV, 2016.
- J. Uhrig, N. Schneider, L. Schneider, U. Franke, T. Brox, and A. Geiger. [Sparsity Invariant CNNs](https://arxiv.org/abs/1708.06500). 3DV, 2017.
