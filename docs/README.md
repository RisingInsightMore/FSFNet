<div align="center">

# Frequency-Guided Spatial-Frequency Collaborative Network for Unregistered Aerial Visible-to-Infrared Image Translation

Submitted to *IEEE Transactions on Geoscience and Remote Sensing* (TGRS) · Under Review

**Project page: <https://risinginsightmore.github.io/FSFNet/>**

[![Venue](https://img.shields.io/badge/Venue-IEEE%20TGRS%20(Under%20Review)-blue)]()
[![Task](https://img.shields.io/badge/Task-Unpaired%20Aerial%20Visible--to--Infrared%20Translation-blue)]()
[![Datasets](https://img.shields.io/badge/Datasets-AVIID--3%20%7C%20Day--DroneVehicle%20%7C%20Night--DroneVehicle-green)]()
[![Code](https://img.shields.io/badge/Code-Partially%20released-yellow)](#code-release)

</div>

---

## Abstract

Visible-to-infrared translation offers a low-cost source of thermal training data for unmanned aerial vehicle (UAV) perception, but it must be learned from unregistered images because airborne visible and infrared sensors are rarely aligned.
Since visible cameras record reflected light and infrared cameras record emitted radiance, the modality gap depends on frequency and region: low-frequency intensities must be re-mapped, boundaries shared by both modalities preserved, and reflection-only textures suppressed.
Existing translators ignore this distinction: spatial-domain models mix all frequencies and blur thermal boundaries, whereas frequency-assisted models inject visible high frequencies uniformly and transfer reflection textures into homogeneous regions.
We propose a frequency-guided spatial-frequency collaborative network (FSFNet), in which the frequency content of the visible image decides where spatial context is retrieved and how much detail each region keeps.
Haar wavelet low- and high-frequency representations act as queries in a frequency-guided cross-attention module, a granularity-aware gating mechanism uses parameter-free local variance to favor smoothing in homogeneous regions and cross-window detail at complex structures, and a training-only auxiliary wavelet decoder anchors the shared features to real infrared spectral structure at no inference cost.
Against nine methods on three public daytime and nighttime UAV benchmarks, FSFNet ranks first in 11 of 18 metric evaluations and within the top two in all 18, with the best LPIPS and SSIM on every dataset.
Over its spatial-only counterpart, it reduces FID by 11.5% and improves PSNR by 0.65 dB on AVIID-3, and the granularity-aware gate improves all six metrics on every dataset.

**Index Terms:** Frequency-guided attention · Granular computing · Unmanned aerial vehicle imagery · Unpaired image translation · Visible-to-infrared image translation · Wavelet transform

---

## Motivation

<div align="center">

![Motivation](figures/motivation.png)

*Motivation of unpaired aerial visible-to-infrared translation. Imaging-physics and sensor differences create a frequency- and region-dependent modality gap, causing blurred boundaries in spatial-only ViTs (Challenge 1) and spurious textures under unregulated frequency guidance (Challenge 2).*

</div>

A visible camera records reflected sunlight, whereas an infrared camera records radiance emitted according to surface temperature and emissivity.
The modality gap is therefore not uniform across frequency bands or image regions: the low-frequency layout must be re-mapped, structural boundaries should be preserved, and reflection-only textures should be suppressed.
These observations define four requirements for unpaired translation: (i) separating the components that need different treatment, (ii) letting them guide translation rather than serve as side information, (iii) determining where high-frequency detail should be preserved, and (iv) retaining infrared spectral structure without paired targets.

## Contributions

1. We formulate the visible-infrared gap in aerial scenes as frequency- and region-dependent and design a dual-path generator around **frequency-guided cross-attention (FGCA)**, in which low- and high-frequency wavelet representations act as attention queries and swap between regular-window and shifted-window streams across layers. The frequency representations are also re-injected at every decoding scale.
2. We propose the **granularity-aware adaptive gating mechanism (GAGM)**, which adapts spatial-frequency fusion to regional complexity through parameter-free structural statistics and a progressive schedule. It keeps high-frequency guidance at complex structures such as building outlines and vehicle contours and suppresses it on homogeneous surfaces such as water and roads, which removes the degradation that unregulated frequency guidance causes in texture-rich daytime scenes.
3. We introduce a **training-only auxiliary wavelet decoder** that anchors the shared bottleneck to the structural and frequency characteristics of real infrared images through wavelet-based reconstruction under unpaired supervision, without additional inference overhead.
4. Experiments on three public aerial benchmarks against nine representative methods show that FSFNet ranks first in **11 of the 18** metric evaluations and within the **top two in all 18**, achieving the best LPIPS and SSIM scores across all three datasets. Ablation studies further demonstrate the complementary contributions of the three components: the auxiliary decoder reduces the nighttime FID of the dual-path model from 58.47 to 19.23, while GAGM further improves all six metrics across all three datasets.

---

## Method

<div align="center">

![Framework](figures/framework.png)

*Overall architecture of FSFNet. The spatial encoder E<sub>s</sub> and Haar wavelet encoder E<sub>f</sub> feed Transformer blocks with FGCA and GAGM, followed by the multiscale frequency-guided decoder D<sub>s</sub>. The auxiliary frequency decoder D<sub>f</sub> is used only during training and discarded at inference.*

</div>

| Requirement | Component | Role |
|:--|:--|:--|
| (i) Separate the components | Haar wavelet frequency encoder E<sub>f</sub> | Two-level Haar DWT with an independent branch per subband; LL features form F<sub>low</sub>, and LH/HL/HH features form F<sub>high</sub> |
| (ii) Let them guide translation | FGCA | F<sub>low</sub> and F<sub>high</sub> serve as queries over spatial keys and values in regular- and shifted-window streams, and swap streams across layers |
| (iii) Decide where detail is preserved | GAGM | A parameter-free variance-based granularity map weights the two streams at each position, phased in by a progressive schedule |
| (iv) Retain infrared spectral structure | Auxiliary wavelet decoder D<sub>f</sub> | Reconstructs real infrared images from predicted Haar subbands in the identity pass; removed at inference |

<div align="center">

![FGCA and GAGM](figures/fgca.png)

*(a) Frequency-guided cross-attention alternates low- and high-frequency wavelet queries between regular and shifted windows across layers, using keys and values projected from spatial features. (b) Granularity-aware adaptive gating progressively blends channel weights with the position terms 1 − G<sub>p</sub> and G<sub>p</sub> for the regular and shifted streams, respectively. The granularity map M and the marked aerial regions are illustrative.*

![Training strategy](figures/strategy.png)

*Two-stage training of FSFNet. (a) Pixel and wavelet-detail losses supervise the shared generator G in reconstructing the original images from masked visible and infrared inputs. (b) The pretrained G is fine-tuned with adversarial, geometric-consistency, and infrared identity losses. The training-only decoder D<sub>f</sub> reconstructs the real infrared input y from its fused features.*

</div>

---

## Results

### Datasets

| Dataset | Illumination | Total Pairs | Train / Test | Resolution (pixels) |
|:--|:-:|:-:|:-:|:-:|
| AVIID-3 | Daytime | 3,216 | 2,412 / 804 | 512 × 512 |
| Day-DroneVehicle | Daytime | 7,660 | 5,745 / 1,915 | 640 × 512 |
| Night-DroneVehicle | Nighttime | 13,140 | 9,855 / 3,285 | 640 × 512 |

During training, visible and infrared images are sampled independently, and the aligned test pairs are used only for evaluation. All images are resized to 256 × 256.

### Comparison with state-of-the-art methods

Over the 18 metric evaluations on the three benchmarks, FSFNet ranks first in 11 and within the top two in all 18, and it achieves the best LPIPS and SSIM on all three datasets. All methods are retrained from their public code with the same data splits, input resolution, and evaluation protocol (Pix2Pix and ImconfuseNet are trained on aligned pairs). Best results are in **bold** and second-best are <u>underlined</u>.

#### (a) AVIID-3

| Method | FID↓ | KID↓ | LPIPS↓ | RMSE↓ | SSIM↑ | PSNR↑ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Pix2Pix | 84.24536 | 0.039870 | 0.284519 | 29.989248 | 0.515265 | 18.956686 |
| CycleGAN | 82.14132 | 0.025350 | 0.300864 | 37.436294 | 0.404162 | 16.847453 |
| CUT | 95.33009 | 0.033596 | 0.350033 | 38.927721 | 0.405757 | 16.492552 |
| EnCo | 84.06712 | 0.028891 | 0.241989 | 26.820914 | 0.499146 | 19.731120 |
| DR-AVIT | 214.85513 | 0.145197 | 0.593349 | 70.787318 | 0.302367 | 11.627863 |
| USTNet | 48.25972 | 0.007257 | <u>0.201932</u> | <u>24.808498</u> | <u>0.579844</u> | <u>20.445146</u> |
| ImconfuseNet | 97.62250 | 0.032440 | 0.283797 | 33.005892 | 0.455096 | 17.926994 |
| CycleMamba | 179.79673 | 0.163505 | 0.649781 | 81.332077 | 0.162434 | 9.975021 |
| AECM | **43.26300** | **0.001933** | 0.246329 | 38.473896 | 0.466449 | 16.835820 |
| **FSFNet (Ours)** | <u>45.00005</u> | <u>0.004547</u> | **0.194302** | **23.714777** | **0.584978** | **20.851626** |

#### (b) Day-DroneVehicle

| Method | FID↓ | KID↓ | LPIPS↓ | RMSE↓ | SSIM↑ | PSNR↑ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Pix2Pix | 160.00029 | 0.137296 | 0.313117 | 54.334250 | 0.353191 | 13.638398 |
| CycleGAN | 94.05906 | 0.054729 | 0.342277 | 58.777830 | 0.268798 | 12.877211 |
| CUT | 445.85667 | 0.532393 | 0.684109 | 73.757324 | 0.063644 | 10.802577 |
| EnCo | 83.00264 | 0.048721 | 0.299899 | 55.599082 | 0.376335 | 13.553605 |
| DR-AVIT | 443.69373 | 0.452442 | 0.853234 | 57.026964 | 0.343010 | 13.132876 |
| USTNet | 28.89656 | 0.003312 | <u>0.224293</u> | 50.231991 | <u>0.478955</u> | 14.544093 |
| ImconfuseNet | 69.78602 | 0.033836 | 0.302829 | <u>48.990387</u> | 0.363916 | <u>14.577407</u> |
| CycleMamba | 244.53473 | 0.199789 | 0.741614 | 75.562867 | 0.129687 | 10.700540 |
| AECM | **25.06893** | **0.000781** | 0.232957 | 54.929075 | 0.431469 | 13.689555 |
| **FSFNet (Ours)** | <u>25.16958</u> | <u>0.001737</u> | **0.209149** | **47.153408** | **0.500442** | **15.094191** |

#### (c) Night-DroneVehicle

| Method | FID↓ | KID↓ | LPIPS↓ | RMSE↓ | SSIM↑ | PSNR↑ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Pix2Pix | 83.18299 | 0.072839 | 0.347109 | 50.658449 | 0.358204 | 14.140496 |
| CycleGAN | 50.52592 | 0.030129 | 0.391831 | 55.457723 | 0.304812 | 13.385118 |
| CUT | 79.82762 | 0.062109 | 0.402816 | 56.226394 | 0.329726 | 13.237177 |
| EnCo | 137.48470 | 0.122597 | 0.596731 | 63.097004 | 0.153195 | 12.238241 |
| DR-AVIT | 39.86782 | 0.020800 | 0.342772 | 52.329855 | 0.359702 | 13.856874 |
| USTNet | 18.32243 | <u>0.003969</u> | <u>0.301761</u> | 49.611037 | <u>0.437849</u> | 14.367633 |
| ImconfuseNet | 68.15952 | 0.048021 | 0.365475 | **46.865640** | 0.335152 | **14.856630** |
| CycleMamba | 311.45272 | 0.342749 | 0.646167 | 63.269658 | 0.206319 | 12.169338 |
| AECM | **17.61687** | 0.004252 | 0.328866 | 57.859153 | 0.346517 | 13.052859 |
| **FSFNet (Ours)** | <u>17.95355</u> | **0.003609** | **0.298798** | <u>48.991262</u> | **0.447708** | <u>14.485825</u> |

### Ablation study

Config. 0 is the spatial-only counterpart of FSFNet. Config. 1 adds the dual-path generator (wavelet encoder, FGCA, and multiscale frequency injection), Config. 2 further adds the auxiliary wavelet decoder, and Config. 3 is the full FSFNet with GAGM.

#### (a) AVIID-3

| Config. | Dual-path generator | Aux. decoder | GAGM | FID↓ | KID↓ | LPIPS↓ | RMSE↓ | SSIM↑ | PSNR↑ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0 | ✗ | ✗ | ✗ | 50.87250 | 0.006881 | 0.208130 | 25.571699 | 0.574911 | 20.204583 |
| 1 | ✓ | ✗ | ✗ | 46.19873 | 0.005581 | 0.204816 | 25.874743 | 0.573891 | 20.171928 |
| 2 | ✓ | ✓ | ✗ | 45.42301 | 0.005299 | 0.196854 | 24.538258 | 0.582915 | 20.591140 |
| 3 | ✓ | ✓ | ✓ | **45.00005** | **0.004547** | **0.194302** | **23.714777** | **0.584978** | **20.851626** |

#### (b) Day-DroneVehicle

| Config. | Dual-path generator | Aux. decoder | GAGM | FID↓ | KID↓ | LPIPS↓ | RMSE↓ | SSIM↑ | PSNR↑ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0 | ✗ | ✗ | ✗ | 27.91764 | 0.003475 | 0.216254 | 47.719773 | 0.486843 | 14.992926 |
| 1 | ✓ | ✗ | ✗ | 25.74340 | 0.002036 | 0.213349 | 48.694017 | 0.493474 | 14.784883 |
| 2 | ✓ | ✓ | ✗ | 27.14012 | 0.002664 | 0.221713 | 49.416147 | 0.487257 | 14.736482 |
| 3 | ✓ | ✓ | ✓ | **25.16958** | **0.001737** | **0.209149** | **47.153408** | **0.500442** | **15.094191** |

#### (c) Night-DroneVehicle

| Config. | Dual-path generator | Aux. decoder | GAGM | FID↓ | KID↓ | LPIPS↓ | RMSE↓ | SSIM↑ | PSNR↑ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0 | ✗ | ✗ | ✗ | 18.39930 | 0.004124 | 0.301192 | **48.862267** | 0.441370 | **14.495124** |
| 1 | ✓ | ✗ | ✗ | 58.47422 | 0.044026 | 0.363766 | 54.264105 | 0.395591 | 13.556499 |
| 2 | ✓ | ✓ | ✗ | 19.23238 | 0.004763 | 0.302936 | 49.074746 | 0.443146 | 14.470825 |
| 3 | ✓ | ✓ | ✓ | **17.95355** | **0.003609** | **0.298798** | 48.991262 | **0.447708** | 14.485825 |

The dual-path generator lowers FID on AVIID-3 and Day-DroneVehicle. At night, where visible frequency cues are weak, the auxiliary decoder brings the FID of the dual-path model back from 58.47 to 19.23; in texture-rich daytime scenes, GAGM reverses the degradation of unregulated frequency guidance. The full model is the most consistent across all three datasets.

### Parameter sensitivity analysis (α)

With frozen weights on AVIID-3 (default granularity percentile *P*<sub>*q*</sub> = 0.95 and window set *w*<sub>*s*</sub> = {2, 4}), varying the blending coefficient α at inference shows monotone degradation on all six metrics as α decreases from the deployed setting (α = 1.00):

<div align="center">

![Sensitivity to alpha](figures/sensitivity_alpha.png)

*Relative change of each metric with respect to α on AVIID-3.*

</div>

| α | FID↓ | KID↓ | LPIPS↓ | RMSE↓ | SSIM↑ | PSNR↑ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0.00 | 46.15020 | 0.004768 | 0.198369 | 24.004132 | 0.580422 | 20.737432 |
| 0.25 | 45.66161 | 0.004723 | 0.196889 | 23.914890 | 0.581888 | 20.772460 |
| 0.50 | 45.33505 | 0.004681 | 0.195614 | 23.833316 | 0.583175 | 20.804590 |
| 0.75 | 45.13495 | 0.004630 | 0.194661 | 23.764240 | 0.584239 | 20.831949 |
| **1.00** | **45.00005** | **0.004547** | **0.194302** | **23.714777** | **0.584978** | **20.851626** |

### Computational complexity

Measured on a single NVIDIA GeForce RTX 5090 GPU with a 256 × 256 input and a batch size of 1 (FLOPs counted with thop; time averaged over 200 forward passes after 50 warm-up passes). G, D, and Others list the parameters of the generator, the discriminator, and the remaining modules.

| Method | Params (M) | FLOPs (G) | Time (ms) | G (M) | D (M) | Others (M) |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Pix2Pix | 57.18 | 36.30 | 2.00 | 54.41 | 2.77 | -- |
| CycleGAN | 28.29 | 113.73 | 18.06 | 22.76 | 5.53 | -- |
| CUT | 16.91 | 128.26 | 6.51 | 11.38 | 5.53 | -- |
| EnCo | 14.66 | 128.26 | 10.68 | 11.38 | 2.77 | F: 0.51 |
| DR-AVIT | 56.84 | 162.67 | 24.56 | 31.69 | 25.15 | -- |
| USTNet | 33.69 | 69.49 | 29.57 | 30.92 | 2.77 | -- |
| ImconfuseNet | 0.28 | 32.31 | 12.33 | 0.26 | 0.02 | -- |
| CycleMamba | 64.63 | 44.78 | 27.38 | 61.86 | 2.77 | -- |
| AECM | 27.22 | 128.26 | 9.23 | 11.38 | 1.18 | S-Attn: 14.66 |
| **FSFNet (Ours)** | 35.44 | 84.30 | 36.14 | 32.67 | 2.77 | -- |

FSFNet translates a 256 × 256 image in 36.14 ms (about 27.7 images per second) with a single forward pass, and the auxiliary decoder adds no inference cost because it is removed after training.

---

## Visualization

From left to right: visible input, Pix2Pix, CycleGAN, CUT, EnCo, USTNet, ImconfuseNet, DR-AVIT, AECM, FSFNet, and ground-truth infrared image.

<div align="center">

![AVIID-3](figures/vis_aviid.jpg)

*Qualitative comparison on AVIID-3.*

![Day-DroneVehicle](figures/vis_day.jpg)

*Qualitative comparison on Day-DroneVehicle.*

![Night-DroneVehicle](figures/vis_night.jpg)

*Qualitative comparison on Night-DroneVehicle.*

</div>

---

## Code release

The core architecture code has been pre-released in this repository, and the complete code will be released upon acceptance of the paper.

| Released now | Released upon acceptance |
|:--|:--|
| Spatial encoder, Haar wavelet frequency encoder, and multiscale frequency-guided decoder (`ours/models/networks.py`) | Implementation of FGCA (`ours/models/fgca.py`) and GAGM (`ours/models/gagm.py`) |
| Two-stage training pipeline: masked-image-modeling pretraining (`ours/models/FSFNet_pretrain.py`) and unpaired translation training (`ours/models/FSFNet.py`) | Implementation of the auxiliary wavelet decoder D<sub>f</sub> |
| Haar wavelet transform, PatchGAN discriminator, data loading, testing, and evaluation scripts | Loss implementations (`ours/models/losses.py`) and pretrained weights |
| Interfaces of FGCA, GAGM, and D<sub>f</sub> with input and output specifications | |
| Training, testing, and evaluation scripts of all compared methods (`baseline/`) | |

### Repository structure

```
baseline/                    # compared methods with our training, testing, and evaluation scripts
├── Pix2Pix/  CycleGAN/  CUT/  EnCo/  DRAVIT/
└── USTNet/   ImconfuseNet/  CycleMamba/  AECM/
ours/
├── pretrain.py              # Stage 1: self-supervised dual-domain pretraining
├── train.py                 # Stage 2: unpaired translation training
├── test.py                  # inference on the test set
├── split_sample.py          # separate generated and real infrared images for evaluation
├── evaluation_metric.py     # LPIPS, SSIM, PSNR, and RMSE
├── models/
│   ├── networks.py          # generator, frequency encoder, decoder, discriminator
│   ├── wavelet_transform.py # Haar DWT / IWT
│   ├── fgca.py              # FGCA interface
│   ├── gagm.py              # GAGM granularity-map interface
│   ├── FSFNet_pretrain.py   # Stage 1 model and losses
│   └── FSFNet.py            # Stage 2 model and losses
├── data/  options/  util/
└── requirements.txt
```

### Data preparation

Each dataset is organized as unpaired visible (A) and infrared (B) folders:

```
datasets/AVIID-3/
├── trainA/   # visible training images
├── trainB/   # infrared training images
├── testA/    # visible test images
└── testB/    # aligned infrared test images (used only for evaluation)
```

AVIID-3 is available from the [AVIID benchmark](https://doi.org/10.34133/remotesensing.0096), and Day-/Night-DroneVehicle are the daytime and nighttime subsets of [DroneVehicle](https://github.com/VisDrone/DroneVehicle).

### Reproducing the baselines

Each method in `baseline/` is trained from scratch under the same data splits, 256 × 256 input resolution, and evaluation protocol as FSFNet:

```bash
cd baseline/USTNet        # or any other method
bash run_train.sh
bash run_test.sh
```

### Usage

The commands below reproduce the settings in the paper and become fully runnable once the remaining modules are released.

```bash
cd ours
pip install -r requirements.txt

# Stage 1: self-supervised dual-domain pretraining (400 epochs, AdamW, cosine restarts)
python pretrain.py --dataroot ./datasets/AVIID-3 --name FSFNet_Pretrain --gpu_ids 0

# Stage 2: unpaired translation (400 epochs, GAGM schedule T_warmup = 200, T_ramp = 300)
python train.py --dataroot ./datasets/AVIID-3 --name FSFNet --gpu_ids 0 \
    --use_pretrain --pretrain_dir ./checkpoints/FSFNet_Pretrain/FSFNet_Pretrain0

# Testing: test images are resized to 256 x 256 without cropping
python test.py --dataroot ./datasets/AVIID-3 --name FSFNet --name_id 0 --gpu_ids 0

# Evaluation of LPIPS, SSIM, PSNR, and RMSE
python split_sample.py --input ./results/FSFNet/test_latest/images
python evaluation_metric.py --real ./results/FSFNet/test_latest/images_real \
    --fake ./results/FSFNet/test_latest/images_fake --out ./results/FSFNet
```

FID and KID (subset size 500) are computed between the generated and real infrared test images in the Inception-v3 feature space.

---

## Citation

The citation will be provided upon publication.

## Acknowledgements

Parts of the data loading and training utilities are adapted from [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix). The `baseline/` folder contains the official implementations of the compared methods, each with the `run_train.sh`, `run_test.sh`, and evaluation scripts used to obtain the results in the paper; please refer to the original repositories and licenses of these methods.

---

<div align="center">
<sub>This work is under review at <em>IEEE Transactions on Geoscience and Remote Sensing</em> (TGRS). The core architecture code has been pre-released, and the complete code will be released upon acceptance.</sub>
</div>
