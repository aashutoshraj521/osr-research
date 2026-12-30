# SigLIP 2 E1 CPU pilot verification

**2026-12-30, bounded inference complete.** The pilot used repeat 1, seed 42 and the original reference view. Its scope ends at known-validation calibration. The [pilot plan](SIGLIP2_E1_CPU_PILOT.md) describes the procedure.

The E1 registry and training verification agree on best epoch 1 of 17. The checkpoint bytes matched SHA-256 `230805a3273e8690bb617c4183c77157e0d655703b1750335bbd0af3703130da`. The verified dataset receipt, approved class split, resolved recipe, bucket bank, ordered text cache and its vectors matched their recorded digests. The Phase 1 evaluation authorization covers E1 and requires operation approvals bound to the actual artifacts. The isolated checkout verified the enabled scoring configuration against its approved digest.

| Bounded check | Measurement |
|---|---:|
| Known-validation instances / source images / classes | 64 / 46 / 41 |
| CPU export time / throughput | 5.582 s / 11.47 instances/s |
| Process time including setup and integrity checks | 19.540 s |
| Peak working set | 2.25 GiB |
| Maximum absolute logit reconstruction error | 0.00001077 |

All source hashes, classifier predictions, logits and three native concept score columns passed inspection. The diagnostic Parquet digest was `56cd75c78931d6637c46efeb96e820643abaf2253d13ba26f336cf089c93b6b8`. This sample verifies inference only. The canonical exports require 412,580 known-training and 27,572 known-validation rows before MLS fitting and calibration.

The process ran below normal priority on four logical CPUs with CUDA uninitialized. E2 remained active. The last four completed training epochs averaged 108.8 instances/s. The baseline CPU load was 6.1–7.9% with 92.8 GiB of available RAM. During the bounded check the sampled load was 9.5%, with 92.6 GiB available and 403.6 GiB free on C:. The short interval gives limited evidence about sustained training throughput.
