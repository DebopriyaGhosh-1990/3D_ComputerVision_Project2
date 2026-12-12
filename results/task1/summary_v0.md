## Task 1 - Canonical 3DGS (GauHuman baseline) on ZJU-MoCap

Trained on camera 4 (100 frames); tested on 22 unseen cameras x 17 frames. LPIPS* = LPIPS(VGG) x 1000.

| Subject | PSNR | SSIM | LPIPS* | PSNR (bbox) | #Gaussians | Train (min) | Peak VRAM (GB) | FPS (full) |
|---|---|---|---|---|---|---|---|---|
| my_377 | 32.24 | 0.9758 | 18.79 | 24.32 | 12,542 | 4.17 | 2.13 | 49.3 |
| my_386 | 33.75 | 0.9692 | 28.72 | 25.01 | 13,296 | 4.38 | 2.03 | 6.8 |
| my_387 | 28.17 | 0.9564 | 39.25 | 20.67 | 9,978 | 3.46 | 2.15 | 19.3 |
| my_392 | 32.23 | 0.9669 | 30.18 | 24.61 | 11,357 | 0.80 | 2.19 | 87.2 |
| mean (4) | 31.60 | 0.9671 | 29.24 | 23.65 | 11,793 | 3.20 | 2.12 | 40.7 |
| GauHuman paper (6 subj.) | 31.34 | 0.9647 | 30.51 | - | ~11,800 | ~1 | - | 189 |

GPU: NVIDIA RTX 6000 Ada Generation. Train (min) = optimisation time from GauHuman's timer. Total GPU-hours (wall clock incl. data loading and periodic evaluation): 0.668.
Only 4 of 6 subjects: not directly comparable with the paper average.
