# Animatable 3D Gaussian Humans from Monocular Video

**Canonical 3D Gaussian Splatting → explicit SMPL rig → animation with unseen motions**, built on
[GauHuman](https://github.com/skhu101/GauHuman) (Hu et al., CVPR 2024) and evaluated on 4 ZJU-MoCap subjects.

| Task 1: Canonical model (360°) | Task 2: Elbow-twist stress test<br><sub>left: LBS · right: DQS</sub> | Task 3: Unseen AMASS motion |
|:---:|:---:|:---:|
| ![turntable](assets/task1_turntable.gif) | ![elbow twist](assets/task2_elbow_twist.gif) | ![walk](assets/task3_walk.gif) |

<sub>All three previews: ZJU-MoCap subject <code>my_377</code>. Task 3 clip: AMASS/ACCAD "walk &amp; turn around", camera 4.</sub>

---

## Highlights

- **Matches or exceeds the published baseline.** On 4 ZJU-MoCap subjects, the reproduced GauHuman model reaches a mean
  **PSNR 31.60 / SSIM 0.9671 / LPIPS\* 29.24** on 22 unseen cameras, compared with 31.34 / 0.9647 / 30.51 in the GauHuman paper
  (6 subjects). Each model trains in a few minutes with **~2.1 GB peak VRAM**. Total compute for Task 1 is **0.67 GPU-hours**.
- **Exact, standalone rig.** The Gaussians are extracted from GauHuman into an explicit rig (SMPL skeleton, per-Gaussian
  skinning weights, rest-pose geometry). LBS posing with this rig reproduces GauHuman's own posing to **0.0000 mm** max
  error and gives **identical PSNR** on every subject.
- **LBS vs Dual-Quaternion Skinning, measured.** In the 180° elbow-twist stress test, LBS collapses Gaussian volume to
  **0.256**. DQS keeps it at **1.000**, which removes the "candy-wrapper" artefact.
- **Proposed method: consistent DQS + neighbour-smoothed skinning weights.** It is training-free. Across 3 unseen AMASS
  motions × 4 subjects it brings **volume loss from 3.99% to 0.00%** and cuts **torn edges by 11%** (3.48% → 3.08%).
  It also **reduces neighbour drift and tearing on every subject**, while held-out-pose image quality stays essentially
  unchanged (PSNR −0.06 dB).
- **Full ablation.** Six rig variants are compared to separate the effect of each component: pose correction, weight
  smoothing, DQS, and a consistent inverse.
- **Novelty is quantified.** The test motions are measured to be far from training: the median joint-angle distance
  to the nearest training pose is 17–28° for AMASS clips, compared with 2–6° between training frames themselves.
- **Reproducible, self-checking pipeline.** Every step prints its inputs and outputs, runs explicit **PASS/FAIL checks**,
  and saves JSON/CSV/figures. Official metrics are independently re-computed per image (PSNR 32.237 official vs 32.236
  re-check on `my_377`). A single `--step patch` command makes GauHuman run on current toolchains, including a
  pure-PyTorch KNN fallback.

---

## Overview

| Task | Script | What it does |
|---|---|---|
| **1. Canonical 3DGS** | `task1_canonical_3dgs.py` | Trains a canonical 3D Gaussian model G = {μ, Σ, α, c} of a person from **one camera** with GauHuman. Evaluates on 22 unseen cameras (PSNR / SSIM / LPIPS), logs compute cost (VRAM, GPU-hours), analyses the learned Gaussians, and exports `.ply` files and a 360° turntable. |
| **2. Rigging** | `task2_rigging.py` | Turns GauHuman's implicit binding into an explicit rig. Verifies that it reproduces GauHuman exactly, then stress-tests **LBS vs DQS** under extreme elbow twist and knee bend (volume, limb radius, neighbour drift). |
| **3. Animation** | `task3_animation.py` | Drives the rig with motions not seen in training: held-out ZJU-MoCap poses (with ground truth) and AMASS clips (no ground truth). Compares six rig variants on image quality, drift, tearing, volume, holes/floaters and FPS. |

---

## Results

Subjects: ZJU-MoCap `my_377`, `my_386`, `my_387`, `my_392`. GPU: NVIDIA RTX 6000 Ada Generation.
LPIPS\* = LPIPS(VGG) × 1000.

### Task 1: Canonical 3DGS (GauHuman baseline)

Trained on camera 4 only (100 frames, 1200 iterations). Tested on 22 unseen cameras × 17 frames (374 images).

| Subject | PSNR ↑ | SSIM ↑ | LPIPS\* ↓ | #Gaussians | Train (min) | Peak VRAM (GB) |
|---|---|---|---|---|---|---|
| my_377 | 32.24 | 0.9758 | 18.79 | 12,542 | 4.17 | 2.13 |
| my_386 | 33.75 | 0.9692 | 28.72 | 13,296 | 4.38 | 2.03 |
| my_387 | 28.17 | 0.9564 | 39.25 | 9,978 | 3.46 | 2.15 |
| my_392 | 32.23 | 0.9669 | 30.18 | 11,357 | 0.80 | 2.19 |
| **Mean (4 subjects)** | **31.60** | **0.9671** | **29.24** | 11,793 | 3.20 | 2.12 |
| GauHuman paper (6 subjects) | 31.34 | 0.9647 | 30.51 | ~11,800 | ~1 | – |

The paper averages 6 subjects and this work averages 4, so the comparison is indicative rather than one-to-one.
Full table: [`results/task1/summary.md`](results/task1/summary.md)

### Task 2: Rigging (LBS vs DQS)

**Rig check:** the explicit LBS rig reproduces GauHuman's posing with a max position error of **0.0000 mm** on all
4 subjects, with the same held-out-view PSNR as Task 1.

**Stress test:** elbow twisted 180°, knee bent 150°. A volume / radius ratio of 1.000 means preserved. Mean over 4 subjects:

| Skinning | PSNR (held-out views) | Twist volume | Twist limb radius | Twist neighbour drift | Knee neighbour drift |
|---|---|---|---|---|---|
| LBS | 31.60 | 0.256 | 0.542 | 34.8% | 31.5% |
| DQS | 31.54 | **1.000** | 1.230 | 54.5% | 45.5% |

**Finding:** DQS preserves volume exactly where LBS collapses it, but neighbouring Gaussians drift apart more.
This trade-off motivates the method in Task 3.
Full table: [`results/task2/summary.md`](results/task2/summary.md)

### Task 3: Animation with unseen motions

**Test motions**
- **Held-out ZJU-MoCap poses** (frames ≥ 500, which come after all training frames) on the 22 non-training cameras, with ground truth.
- **3 AMASS (ACCAD) clips**, without ground truth: *walk & turn around* (120 frames), *martial-arts front kick* (70 frames),
  *urban gestures* (120 frames). They are rendered from cameras 4, 12 and 20.

**Main result: baseline (GauHuman LBS) vs ours (consistent DQS + neighbour-smoothed weights), mean over 4 subjects**

| Method | PSNR held-out views | PSNR held-out poses | SSIM poses | LPIPS\* poses | Mask IoU | Drift % ↓ | Torn % ↓ | Volume loss % ↓ | Holes % ↓ |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 31.60 | 31.61 | 0.9673 | 28.5 | 0.894 | 12.16 | 3.483 | 3.99 | 3.7 |
| **Ours** | 31.53 | 31.56 | 0.9670 | 28.8 | 0.893 | **12.01** | **3.084** | **0.00** | **3.5** |

Per subject, ours lowers both drift and torn edges on **all 4 subjects**:

| Subject | Drift % (baseline → ours) | Torn % (baseline → ours) | Volume loss % (baseline → ours) |
|---|---|---|---|
| my_377 | 9.22 → 9.00 | 1.622 → 1.152 | 3.52 → 0.00 |
| my_386 | 13.42 → 13.19 | 4.454 → 4.042 | 3.94 → 0.00 |
| my_387 | 15.31 → 15.30 | 5.602 → 5.360 | 4.56 → 0.00 |
| my_392 | 10.69 → 10.54 | 2.254 → 1.782 | 3.93 → 0.00 |

**Ablation (mean over 4 subjects)**

| Variant | PSNR held-out poses | Drift % | Torn % | Volume loss % | FPS |
|---|---|---|---|---|---|
| `gauhuman`: GauHuman baseline (LBS + learned pose correction) | 31.61 | 12.16 | 3.483 | 3.99 | 16 |
| `lbs_nopc`: LBS, no pose correction | 31.26 | 12.18 | 3.555 | 3.97 | 16 |
| `lbs_smooth`: LBS + smoothed weights | 31.61 | 11.59 | 2.690 | 4.10 | 16 |
| `dqs`: DQS (LBS inverse) | 31.56 | 12.60 | 3.888 | 0.00 | 14 |
| `dqs_c`: consistent DQS | 31.56 | 12.55 | 3.885 | 0.00 | 14 |
| **`ours`: consistent DQS + smoothed weights** | 31.56 | 12.01 | 3.084 | **0.00** | 14 |

**What the ablation shows**
- **Weight smoothing** is what reduces drift and tearing (`lbs_smooth`, `ours`).
- **DQS** is what removes volume loss (`dqs`, `dqs_c`, `ours`).
- **`ours` combines both benefits.** It is the only variant with zero volume loss *and* lower tearing than the baseline.
- **A consistent inverse is needed for an exact rest pose.** `dqs_c` and `ours` reproduce the canonical pose to < 0.001 mm. Plain `dqs` has an 11–19 mm canonical error.
- **GauHuman's learned pose correction** adds about +0.35 dB on held-out poses (`gauhuman` vs `lbs_nopc`).

The trade-off is speed: the DQS variants render at about 14 FPS end-to-end, compared with about 16 FPS for LBS.

![ablation](results/task3/fig_summary_ablation.png)

Full tables: [`results/task3/summary.md`](results/task3/summary.md)

---

## Method notes

- **LBS:** μ′ = Σⱼ wᵢⱼ (Rⱼ μ + tⱼ),  Σ′ = A Σ Aᵀ with A = Σⱼ wᵢⱼ Rⱼ.
- **DQS** (Kavan et al., 2007): blends unit dual quaternions instead of matrices, so every Gaussian moves rigidly
  and does not shrink when a joint twists.
- **Consistent DQS:** the canonical → rest mapping also uses DQS, so the rig is rigid in both directions and
  reproduces the canonical pose exactly.
- **Neighbour-smoothed weights:** w̃ᵢ = Σₖ aᵢₖ wₖ / Σₖ aᵢₖ over the K = 8 nearest canonical Gaussians, with
  aᵢₖ = exp(−dᵢₖ² / 2σ²) and σ² the median squared neighbour distance (one pass). This changes the dominant bone of
  only about 2% of Gaussians, yet neighbouring Gaussians then follow nearly the same bones and stay together under new motions.

---

## Repository structure

```
.
├── task1_canonical_3dgs.py     # Task 1: setup, data, training, evaluation, canonical analysis
├── task2_rigging.py            # Task 2: explicit rig, verification, LBS vs DQS stress test
├── task3_animation.py          # Task 3: unseen motions, six rig variants, animation metrics
├── requirements.txt            # pinned Python packages (Python 3.8, PyTorch 2.0.0 + CUDA 11.8)
├── results/
│   ├── task1/                  # per-subject metrics, training curves, .ply exports, turntable GIFs, summary
│   ├── task2/                  # per-subject rig (rig.pt / rig.npz), weight figures, stress-test GIFs, summary
│   └── task3/                  # per-subject held-out metrics, AMASS animation GIFs, ablation figure, summary
├── logs/                       # training / run logs
└── GauHuman/                   # NOT included: clone it yourself (see Setup)
```

---

## Setup

### 1. Clone this repo and GauHuman

```bash
git clone https://github.com/DebopriyaGhosh-1990/3D_ComputerVision_Project2.git
cd 3D_ComputerVision_Project2

git clone https://github.com/skhu101/GauHuman.git
cd GauHuman && git checkout 732ec0d && cd ..
```

### 2. Apply compatibility fixes (before building the CUDA extensions)

```bash
python task1_canonical_3dgs.py --step patch
```

This adds missing `#include`s to the CUDA submodules (`simple-knn`, `diff-gaussian-rasterization`) and fixes an image
dtype issue with Pillow ≥ 11. If `KNN_CUDA` is not installed, it also writes an exact pure-PyTorch KNN fallback
(`GauHuman/knn_cuda.py`).

### 3. Build the environment

Tested with Python 3.8, PyTorch 2.0.0 + CUDA 11.8 on an NVIDIA RTX 6000 Ada.

```bash
conda create -n gauhuman python=3.8 -y
conda activate gauhuman
pip install -r requirements.txt
pip install GauHuman/submodules/diff-gaussian-rasterization
pip install GauHuman/submodules/simple-knn
```

All package versions are pinned in [`requirements.txt`](requirements.txt). The two CUDA extensions are not on PyPI, so
they are built from GauHuman's own source. See the [GauHuman README](https://github.com/skhu101/GauHuman) if the
build fails. Then check the setup:

```bash
python task1_canonical_3dgs.py --step env
```

### 4. Get the data (not included because of licenses)

| Data | Source | Location |
|---|---|---|
| ZJU-MoCap (refined, as used by GauHuman): `my_377`, `my_386`, `my_387`, `my_392` | see the GauHuman README / [ZJU-MoCap](https://github.com/zju3dv/neuralbody) | pass the archive with `--archive`; extracted to `GauHuman/data/zju_mocap_refine/` |
| SMPL neutral model `SMPL_NEUTRAL.pkl` | [SMPL](https://smpl.is.tue.mpg.de/) (registration) | `GauHuman/assets/SMPL_NEUTRAL.pkl` |
| AMASS motions (ACCAD), Task 3 only | [AMASS](https://amass.is.tue.mpg.de/) (registration) | any folder, passed with `--amass` |

---

## Usage

Run all commands from the repo root, the folder that contains the scripts and `GauHuman/`.

### Task 1

```bash
python task1_canonical_3dgs.py --step inspect   --archive /path/to/my_377.tar.gz
python task1_canonical_3dgs.py --step extract   --archive /path/to/my_377.tar.gz
python task1_canonical_3dgs.py --step data
python task1_canonical_3dgs.py --step smpl
python task1_canonical_3dgs.py --step train       # add --iterations 300 for a quick test
python task1_canonical_3dgs.py --step eval
python task1_canonical_3dgs.py --step canonical
python task1_canonical_3dgs.py --step summary

# or all at once:
python task1_canonical_3dgs.py --step all --archive /path/to/my_377.tar.gz
```

The protocol is identical to GauHuman's dataset reader:
- **Train:** camera 4, frames 0–495 every 5th (100 images), half resolution.
- **Test:** the other 22 cameras, frames 0–480 every 30th (374 images).
- **Held out:** frames ≥ 500 are kept for Task 3.

### Task 2 (requires Task 1 for the subject)

```bash
python task2_rigging.py --step bind    --subject my_377
python task2_rigging.py --step verify  --subject my_377
python task2_rigging.py --step stress  --subject my_377
python task2_rigging.py --step compare --subject my_377
python task2_rigging.py --step summary

# or all at once:
python task2_rigging.py --step all --subject my_377
```

### Task 3 (requires Tasks 1 and 2 for the subject)

```bash
python task3_animation.py --step motions --subject my_377 --amass /path/to/AMASS/ACCAD
python task3_animation.py --step rigs    --subject my_377
python task3_animation.py --step heldout --subject my_377
python task3_animation.py --step animate --subject my_377
python task3_animation.py --step summary
```

`--amass` accepts motion files or a folder. For a folder, the first `--max_clips` motion files found are used.

---

## Acknowledgements

- [GauHuman](https://github.com/skhu101/GauHuman): Hu et al., *GauHuman: Articulated Gaussian Splatting from Monocular Human Videos*, CVPR 2024 (S-Lab License 1.0)
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting): Kerbl et al., SIGGRAPH 2023
- [ZJU-MoCap / Neural Body](https://github.com/zju3dv/neuralbody): Peng et al., CVPR 2021
- [SMPL](https://smpl.is.tue.mpg.de/): Loper et al., SIGGRAPH Asia 2015
- [AMASS](https://amass.is.tue.mpg.de/): Mahmood et al., ICCV 2019
- Kavan et al., *Skinning with Dual Quaternions*, I3D 2007

The datasets and the SMPL model are **not** redistributed here. Obtain them from the official sources under their licenses.