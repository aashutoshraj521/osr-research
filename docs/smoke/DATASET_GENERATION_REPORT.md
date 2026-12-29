# GPU smoke test · 7 December 2026

Five local validation photographs from four classes supplied seven valid target boxes. Two photographs had two targets each. The smoke labels came from the prior local matched metadata and the 1,000-class timm synset list. No reference segmentation masks were used. These results do not measure full dataset coverage or segmentation accuracy.

| Check | Result |
| --- | ---: |
| Sources eligible / tested | 5 / 5 |
| Objects extracted / prompted | 7 / 7 |
| Active train / validation | 0 / 7 |
| Exclusions, empty masks, failures, quarantines, duplicate pairs | 0 |
| Pass / review | 3 / 4 |
| Dilation radii 0 / 1 / 2 px | 0 / 3 / 4 |
| Canvas side | 211–474 px |
| Native widths / heights | 211–465 / 74–474 px |
| Occupancy range | 13.74%–79.81% |
| Odd padding differences | 3 |
| Maximum opposite padding imbalance | 1 px |

The fresh run at 9e7cdbd measured 27.61 seconds from inventory start through audit and 5,021,764 logical bytes at measurement. A fresh process reused all seven results and repeated the audit in 2.67 seconds. The accompanying manifests reflect that restart. Timings exclude interpreter setup and checkpoint preflight. SHA-256 matched across both independent smoke builds for 56 artifact PNGs and the local contact sheet. This comparison does not guarantee bitwise reproducibility across systems.

The audit decoded the physical copies, checked image and XML digests, reloaded native masks and transparent crops, recomputed guarded expansion, rebuilt the square RGB and mask and compared pixels and padding. Seven automated tests covered additional synthetic edge cases including radius zero, both thresholds, duplicate handling, malformed data, EXIF transforms, disconnected parts, square crops, black foreground and seed order independence.

Full construction stopped at preflight. Extrapolating 5,034,942 logical bytes over five eligible images to 1,331,167 sources with a 25% allowance yields 1,675,587,159,328 bytes. HDD had 986,560,475,136 bytes free. This is a rough planning estimate. Eligibility, crop sizes, cluster allocation, origin archives and transient storage can materially change capacity needs.
