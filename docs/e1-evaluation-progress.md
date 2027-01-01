# SigLIP 2 E1 evaluation

Updated 2027-01-01T17:12:23+05:30 · paused · euclidean-verify

Seed 42, best epoch 1, CPU cores 44, 46, 48 and 50, below normal priority. Elapsed 42.64 h.

Training SIGLIP2-E3 · last completed epoch 17 · 61.62 instances/s.

CPU 13.9% · available RAM 92.8 GiB · free disk 391.4 GiB. Disk I/O 14.9 MiB/s.

| Known export | Processed | Target |
|---|---:|---:|
| known_train | 412,580 | 412,580 |
| known_validation | 27,572 | 27,572 |

See local evaluation log for the recorded failure or resource limit.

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
| energy-calibration | completed |
| euclidean-fit | completed |
| euclidean-verify | paused |
| euclidean-calibration | deferred |
| cosine-fit | deferred |
| cosine-verify | deferred |
| cosine-calibration | deferred |
| gaussian-fit | deferred |
| gaussian-verify | deferred |
| gaussian-calibration | deferred |
| mahalanobis-fit | deferred |
| mahalanobis-verify | deferred |
| mahalanobis-calibration | deferred |
| costarr-fit | deferred |
| costarr-verify | deferred |
| costarr-calibration | deferred |
| openmax-fit | deferred |
| openmax-verify | deferred |
| openmax-calibration | deferred |
| knn-fit | deferred |
| knn-verify | deferred |
| knn-calibration | deferred |
| gmm-fit | deferred |
| gmm-verify | deferred |
| gmm-calibration | deferred |
| ovr-fit | deferred |
| original-known_test | deferred |
| original-unknown_test | deferred |
| foreground-known_test | deferred |
| foreground-unknown_test | deferred |
| mls-original | deferred |
| mls-foreground | deferred |
| msp-original | deferred |
| msp-foreground | deferred |
| energy-original | deferred |
| energy-foreground | deferred |
| euclidean-original | deferred |
| euclidean-foreground | deferred |
| cosine-original | deferred |
| cosine-foreground | deferred |
| gaussian-original | deferred |
| gaussian-foreground | deferred |
| mahalanobis-original | deferred |
| mahalanobis-foreground | deferred |
| costarr-original | deferred |
| costarr-foreground | deferred |
| openmax-original | deferred |
| openmax-foreground | deferred |
| knn-original | deferred |
| knn-foreground | deferred |
| gmm-original | deferred |
| gmm-foreground | deferred |
| ovr-original | deferred |
| ovr-foreground | deferred |
| scores | deferred |
| diagnostics | deferred |
| semantic-original | deferred |
| semantic-foreground | deferred |
| representation | deferred |
| final | deferred |

[Machine-readable progress](e1-evaluation-progress.json) · [Training report](training-progress.md)
