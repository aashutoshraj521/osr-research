# SigLIP 2 E1 evaluation

Updated 2027-01-01T14:12:12+05:30 · running · energy-calibration

Seed 42, best epoch 1, CPU cores 44, 46, 48 and 50, below normal priority. Elapsed 39.63 h.

Training SIGLIP2-E3 · last completed epoch 15 · 60.57 instances/s.

CPU 13.4% · available RAM 86.4 GiB · free disk 391.3 GiB. Disk I/O 35.9 MiB/s.

| Known export | Processed | Target |
|---|---:|---:|
| known_train | 412,580 | 412,580 |
| known_validation | 27,572 | 27,572 |

| Validation score | Threshold | Acceptance | Ties |
|---|---:|---:|---:|
| mls | -1.4061928 | 0.950094 | 3 |
| max_image_text_cosine | 0.13626345 | 0.950094 | 3 |
| max_sigmoid | 0.19683525 | 0.950094 | 3 |
| mcm | 0.0016091091 | 0.950022 | 1 |

| Stage | Status |
|---|---|
| known_validation | completed |
| known_train | completed |
| mls-calibration | completed |
| msp-fit | completed |
| msp-verify | completed |
| msp-calibration | completed |
| energy-fit | completed |
| energy-verify | completed |
| energy-calibration | running |
| euclidean-fit | queued |
| euclidean-verify | queued |
| euclidean-calibration | queued |
| cosine-fit | queued |
| cosine-verify | queued |
| cosine-calibration | queued |
| gaussian-fit | queued |
| gaussian-verify | queued |
| gaussian-calibration | queued |
| mahalanobis-fit | queued |
| mahalanobis-verify | queued |
| mahalanobis-calibration | queued |
| costarr-fit | queued |
| costarr-verify | queued |
| costarr-calibration | queued |
| openmax-fit | queued |
| openmax-verify | queued |
| openmax-calibration | queued |
| knn-fit | queued |
| knn-verify | queued |
| knn-calibration | queued |
| gmm-fit | queued |
| gmm-verify | queued |
| gmm-calibration | queued |
| ovr-fit | queued |
| original-known_test | queued |
| original-unknown_test | queued |
| foreground-known_test | queued |
| foreground-unknown_test | queued |
| mls-original | queued |
| mls-foreground | queued |
| msp-original | queued |
| msp-foreground | queued |
| energy-original | queued |
| energy-foreground | queued |
| euclidean-original | queued |
| euclidean-foreground | queued |
| cosine-original | queued |
| cosine-foreground | queued |
| gaussian-original | queued |
| gaussian-foreground | queued |
| mahalanobis-original | queued |
| mahalanobis-foreground | queued |
| costarr-original | queued |
| costarr-foreground | queued |
| openmax-original | queued |
| openmax-foreground | queued |
| knn-original | queued |
| knn-foreground | queued |
| gmm-original | queued |
| gmm-foreground | queued |
| ovr-original | queued |
| ovr-foreground | queued |
| scores | queued |
| diagnostics | queued |
| semantic-original | queued |
| semantic-foreground | queued |
| representation | queued |
| final | queued |

[Machine-readable progress](e1-evaluation-progress.json) · [Training report](training-progress.md)
