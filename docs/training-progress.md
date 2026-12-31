# Training progress

Updated 2026-12-31T22:00:02+05:30 · seed 42 · repeat 1

**training** · process running · queue PID 18316 · supervisor PID 40696

Hourly task `OSR-Phase1-SigLIP2-Hourly` · heartbeat age 42169.4 s · pending issue posts 0

GPU 59% · 69 °C · VRAM 5203/20475 MiB · RAM 33.98 GiB used · disk 391.06 GiB free

## Architecture progress

| Architecture | Status counts |
|---|---|
| siglip2 | 2 completed, 1 running, 2 queued |
| resnet50 | 5 on hold |
| vit | 5 on hold |
| hiera | 5 on hold |
| convnextv2 | 5 on hold |
| dinov3 | 5 on hold |

## Experiment queue

| Position | Experiment | Stage | Status | Epochs | Best | Latest | Patience left |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | SIGLIP2-E1 | finetune | completed | 17 | 1 | 17 | 0 |
| 2 | SIGLIP2-E2 | finetune | completed | 17 | 1 | 17 | 0 |
| 3 | SIGLIP2-E3 | finetune | running | 7 | 5 | 7 | 13 |
| 4 | SIGLIP2-E4 | finetune | queued | 0 | unavailable | unavailable | unavailable |
| 5 | SIGLIP2-E5 | finetune | queued | 0 | unavailable | unavailable | unavailable |
| 6 | RESNET-E1 | train | on hold | 0 | unavailable | unavailable | unavailable |
| 7 | RESNET-E2 | train | on hold | 0 | unavailable | unavailable | unavailable |
| 8 | RESNET-E3 | train | on hold | 0 | unavailable | unavailable | unavailable |
| 9 | RESNET-E4 | train | on hold | 0 | unavailable | unavailable | unavailable |
| 10 | RESNET-E5 | train | on hold | 0 | unavailable | unavailable | unavailable |
| 11 | VIT-E1 | supcon_stage1 | on hold | 0 | unavailable | unavailable | unavailable |
| 12 | VIT-E2 | supcon_stage1 | on hold | 0 | unavailable | unavailable | unavailable |
| 13 | VIT-E3 | supcon_stage1 | on hold | 0 | unavailable | unavailable | unavailable |
| 14 | VIT-E4 | supcon_stage1 | on hold | 0 | unavailable | unavailable | unavailable |
| 15 | VIT-E5 | supcon_stage1 | on hold | 0 | unavailable | unavailable | unavailable |
| 16 | HIERA-E1 | mae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 17 | HIERA-E2 | mae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 18 | HIERA-E3 | mae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 19 | HIERA-E4 | mae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 20 | HIERA-E5 | mae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 21 | CONVNEXTV2-E1 | fcmae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 22 | CONVNEXTV2-E2 | fcmae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 23 | CONVNEXTV2-E3 | fcmae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 24 | CONVNEXTV2-E4 | fcmae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 25 | CONVNEXTV2-E5 | fcmae_pretrain | on hold | 0 | unavailable | unavailable | unavailable |
| 26 | DINOV3-E1 | ssl | on hold | 0 | unavailable | unavailable | unavailable |
| 27 | DINOV3-E2 | ssl | on hold | 0 | unavailable | unavailable | unavailable |
| 28 | DINOV3-E3 | ssl | on hold | 0 | unavailable | unavailable | unavailable |
| 29 | DINOV3-E4 | ssl | on hold | 0 | unavailable | unavailable | unavailable |
| 30 | DINOV3-E5 | ssl | on hold | 0 | unavailable | unavailable | unavailable |

### SIGLIP2-E1

Training and validation seconds 39253.10574149999 · stage seconds 42960.768 · current epoch unavailable · within-epoch progress unavailable · completion estimate unavailable

Early stopping early_stopping · optimizer steps 219181

Best checkpoint verified · `230805a3273e8690bb617c4183c77157e0d655703b1750335bbd0af3703130da`

Latest checkpoint verified · `5d83324f8783e7b5a15717fd1e4b8c1931cf96be3ee1de2f11aa6022f1e983b2`

| Metric | Best | Latest |
|---|---:|---:|
| train_loss | 0.001461231 | 5.475698e-06 |
| train_top1 | 0.8621951 | 0.999777 |
| validation_loss | 0.003346431 | 0.005728167 |
| validation_balanced_accuracy | 0.692871 | 0.6852908 |
| validation_top1 | 0.666038 | 0.6551211 |
| validation_top5 | 0.8183302 | 0.7959161 |
| validation_macro_precision | 0.7169141 | 0.7167663 |
| validation_macro_recall | 0.692871 | 0.6852908 |
| validation_macro_f1 | 0.6810954 | 0.677551 |
| validation_auroc | 0.7704578 | 0.7319514 |
| validation_oscr | 0.5879059 | 0.5664179 |
| validation_pr_auc | 0.9119757 | 0.8976872 |
| validation_tnr_at_95_tpr | unavailable | unavailable |

Post-training evaluation unavailable.

### SIGLIP2-E2

Training and validation seconds 68330.82931080004 · stage seconds 72179.44 · current epoch unavailable · within-epoch progress unavailable · completion estimate unavailable

Early stopping early_stopping · optimizer steps 219181

Best checkpoint verified · `427dab19a861d088f37792c8549d0f34f001ad658cb5eae0a85068b746841fc7`

Latest checkpoint verified · `f1870ac106b6ba16db3810e3624135eea81da950becc036bf05a37deb49cb3b6`

| Metric | Best | Latest |
|---|---:|---:|
| train_loss | 0.00149533 | 2.227481e-05 |
| train_top1 | 0.8586782 | 0.9983227 |
| validation_loss | 0.00360458 | 0.005568133 |
| validation_balanced_accuracy | 0.6664731 | 0.6595252 |
| validation_top1 | 0.6362977 | 0.625816 |
| validation_top5 | 0.7951545 | 0.7718337 |
| validation_macro_precision | 0.694737 | 0.7056824 |
| validation_macro_recall | 0.6664731 | 0.6595252 |
| validation_macro_f1 | 0.6543927 | 0.6528502 |
| validation_auroc | 0.7531412 | 0.7163978 |
| validation_oscr | 0.5595658 | 0.5414234 |
| validation_pr_auc | 0.9062572 | 0.8921431 |
| validation_tnr_at_95_tpr | unavailable | unavailable |

Post-training evaluation unavailable.

### SIGLIP2-E3

Training and validation seconds 44626.29219130005 · stage seconds 50674.2 · current epoch 8 · within-epoch progress unavailable · completion estimate unavailable

Early stopping tracking · optimizer steps 90251

Best checkpoint verified · `9bfe7971178fd3e118544f8c1f84b7c2bb9633c3855ecf61290987ede15bffa7`

Latest checkpoint verified · `88248c37e10cecf819f74c61c9c97819c354931be4df6c791569eaccfd4ae02d`

| Metric | Best | Latest |
|---|---:|---:|
| train_loss | 0.0004480429 | 0.0002866093 |
| train_top1 | 0.9490688 | 0.9685585 |
| validation_loss | 0.002793232 | 0.003270865 |
| validation_balanced_accuracy | 0.7376192 | 0.7304783 |
| validation_top1 | 0.72327 | 0.7166691 |
| validation_top5 | 0.8713187 | 0.8655883 |
| validation_macro_precision | 0.7634669 | 0.7610127 |
| validation_macro_recall | 0.7376192 | 0.7304783 |
| validation_macro_f1 | 0.7343682 | 0.729273 |
| validation_auroc | 0.757502 | 0.7567496 |
| validation_oscr | 0.6226481 | 0.6170567 |
| validation_pr_auc | 0.9084846 | 0.9096184 |
| validation_tnr_at_95_tpr | unavailable | unavailable |

Post-training evaluation unavailable.

## Issues and recovery

- Supervisor absent
- Training event observer absent
- Supervisor resource heartbeat is stale
- 45 EXIF warnings recorded in training logs

Full epoch histories and recorded recovery events are in the [JSON report](training-progress.json).
