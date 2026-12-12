## Task 2 - Rigging the canonical Gaussians to the SMPL skeleton

Rig check: the explicit LBS rig reproduces GauHuman's posing (max position error) and its held-out-view quality.
Stress test: elbow twisted 180 deg, knee bent 150 deg from the canonical pose (no pose correction).

| Subject | max rig error (mm) | PSNR LBS | PSNR DQS | Twist volume LBS | Twist volume DQS | Twist radius LBS | Twist radius DQS | Twist drift LBS | Twist drift DQS | Knee drift LBS | Knee drift DQS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| my_377 | 0.0000 | 32.24 | 32.09 | 0.263 | 1.000 | 0.559 | 1.266 | 35.9% | 54.5% | 33.5% | 44.7% |
| my_386 | 0.0000 | 33.75 | 33.67 | 0.239 | 1.000 | 0.515 | 1.208 | 33.8% | 54.9% | 27.5% | 39.4% |
| my_387 | 0.0000 | 28.17 | 28.17 | 0.266 | 1.000 | 0.541 | 1.175 | 34.5% | 56.4% | 25.6% | 38.0% |
| my_392 | 0.0000 | 32.23 | 32.21 | 0.258 | 1.000 | 0.552 | 1.273 | 34.9% | 52.4% | 39.5% | 60.1% |
| mean (4) | 0.0000 | 31.60 | 31.54 | 0.256 | 1.000 | 0.542 | 1.230 | 34.8% | 54.5% | 31.5% | 45.5% |

Volume / radius ratio: 1.000 = preserved. Drift: mean relative change in distance between neighbouring Gaussians.
