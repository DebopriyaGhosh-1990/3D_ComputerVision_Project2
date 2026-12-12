## Task 3 - Animation with unseen motions

Held-out views: Task 1 split (22 unseen cameras, training frames). Held-out poses: ZJU frames >= 500, the 22 non-training cameras. AMASS columns: mean over clips and frames. LPIPS* = LPIPS x 1000.

### Main result: baseline (GauHuman LBS) vs ours (consistent DQS + neighbour-smoothed weights)

| Subject / method | PSNR held-out views | PSNR held-out poses | SSIM poses | LPIPS* poses | mask IoU | drift % | torn % | volume loss % | holes % | floaters % | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| my_377 baseline | 32.24 | 31.43 | 0.9733 | 20.5 | 0.893 | 9.22 | 1.622 | 3.52 | 4.2 | 0.00 | 16 |
| my_377 ours | 32.09 | 31.37 | 0.9730 | 20.9 | 0.892 | 9.00 | 1.152 | 0.00 | 4.0 | 0.00 | 15 |
| my_386 baseline | 33.75 | 33.05 | 0.9666 | 30.6 | 0.895 | 13.42 | 4.454 | 3.94 | 3.5 | 0.00 | 16 |
| my_386 ours | 33.66 | 32.96 | 0.9663 | 31.0 | 0.894 | 13.19 | 4.042 | 0.00 | 3.3 | 0.01 | 14 |
| my_387 baseline | 28.17 | 28.66 | 0.9592 | 35.2 | 0.895 | 15.31 | 5.602 | 4.56 | 3.5 | 0.00 | 16 |
| my_387 ours | 28.16 | 28.60 | 0.9589 | 35.7 | 0.894 | 15.30 | 5.360 | 0.00 | 3.4 | 0.01 | 15 |
| my_392 baseline | 32.23 | 33.32 | 0.9700 | 27.5 | 0.892 | 10.69 | 2.254 | 3.93 | 3.5 | 0.00 | 16 |
| my_392 ours | 32.21 | 33.29 | 0.9698 | 27.7 | 0.892 | 10.54 | 1.782 | 0.00 | 3.4 | 0.00 | 15 |
| **mean baseline** | 31.60 | 31.61 | 0.9673 | 28.5 | 0.894 | 12.16 | 3.483 | 3.99 | 3.7 | 0.00 | 16 |
| **mean ours** | 31.53 | 31.56 | 0.9670 | 28.8 | 0.893 | 12.01 | 3.084 | 0.00 | 3.5 | 0.00 | 14 |

### Ablation (mean over 4 subjects)

| Variant | PSNR held-out views | PSNR held-out poses | SSIM poses | LPIPS* poses | mask IoU | drift % | torn % | volume loss % | holes % | floaters % | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gauhuman: GauHuman baseline (LBS) | 31.60 | 31.61 | 0.9673 | 28.5 | 0.894 | 12.16 | 3.483 | 3.99 | 3.7 | 0.00 | 16 |
| lbs_nopc: LBS, no pose correction | 31.20 | 31.26 | 0.9667 | 28.8 | 0.894 | 12.18 | 3.555 | 3.97 | 3.1 | 0.00 | 16 |
| lbs_smooth: LBS + smoothed weights | 31.59 | 31.61 | 0.9673 | 28.5 | 0.894 | 11.59 | 2.690 | 4.10 | 3.7 | 0.00 | 16 |
| dqs: DQS (Task 2, LBS inverse) | 31.54 | 31.56 | 0.9670 | 28.8 | 0.893 | 12.60 | 3.888 | 0.00 | 3.5 | 0.00 | 14 |
| dqs_c: consistent DQS | 31.53 | 31.56 | 0.9670 | 28.8 | 0.893 | 12.55 | 3.885 | 0.00 | 3.5 | 0.00 | 14 |
| ours: consistent DQS + smoothed w | 31.53 | 31.56 | 0.9670 | 28.8 | 0.893 | 12.01 | 3.084 | 0.00 | 3.5 | 0.00 | 14 |

Ours vs baseline: held-out poses PSNR -0.06 dB, drift -1%, torn edges -11%, volume loss 0.00% vs 3.99%.

Compute (heldout + animate, per subject): my_377 9.4 min / 0.98 GB, my_386 9.7 min / 0.98 GB, my_387 9.4 min / 0.98 GB, my_392 9.2 min / 0.98 GB
