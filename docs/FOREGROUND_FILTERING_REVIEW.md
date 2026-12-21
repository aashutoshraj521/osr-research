# Foreground component filtering efficiency review

2026-12-21 · Experimental aggregate · Researcher approval pending

The authorized five-way comparison targets the production resource gate of 125 hours and the 100 GiB free-space reserve. The approved P5 pipeline (C2 + D_adapt, frozen DINOv2 Giant/14) previously projected 316.78 construction hours. This aggregate documents exploratory findings from [test-research commit b81bb69](https://github.com/aashutoshraj521/test-research/commit/b81bb69d6576aa0dab419d838a53258abc260dcb). Scientific approval and production changes remain governed by the [implementation record](IMPLEMENTATION_RECORD.md).

## Measured comparison

The quality comparison reuses 2,352 raw HQ-SAM 2 instances and 11,366 components from 1,000 photographs. It uses the existing source-disjoint calibration and evaluation labels. Primary pixel results exclude all 23 verified instances from calibration photographs, leaving 130 verified instances across 110 sources. The full 153-instance reference set previously informed method selection and is a retrospective sensitivity check. Component F1 uses 88 unambiguous held-out secondary labels. The runtime projection uses the same historical 128-source, 147-box benchmark, including its 631-component mask, with actual native-output extraction and pixel audit for every candidate.

| Method | mIoU | Boundary F1 | FG recall | Component F1 | Failure rate | Projected hours | Speedup vs 316.78h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 All-component + D_adapt | 0.867695 | 0.892546 | 0.937303 | 0.724638 | 3.85% | 64.40 | 4.92× |
| P2 Reference-only + D_adapt | 0.864747 | 0.887884 | 0.931072 | 0.000000 | 4.62% | 64.53 | 4.91× |
| P3 Geometry + D_adapt | 0.867695 | 0.892546 | 0.937303 | 0.724638 | 3.85% | 66.48 | 4.76× |
| P4 ViT-Small + D_adapt | 0.867632 | 0.892569 | 0.937184 | 0.717557 | 3.85% | 94.86 | 3.34× |
| P5 Approved ViT-Giant + D_adapt | 0.867584 | 0.891894 | 0.937080 | 0.724409 | 3.85% | 283.53 | 1.12× |

The primary P1−P5 mIoU difference is +0.000111 (source-grouped 95% CI +0.000012 to +0.000240), boundary F1 +0.000652 (−0.000138 to +0.001896), and recall +0.000223 (+0.000080 to +0.000403). The full retrospective 153-instance mIoU difference is −0.000182 (−0.000600 to +0.000120). The proposed review margins are met in these data. Component F1 difference is +0.00023 (−0.0541 to +0.0597). These exploratory reanalyses cannot establish general equivalence or downstream OSR performance.

P3 removes only 398 pixels across 150 components in the complete study and rejects no manually labeled held-out secondary components. ViT-Small calibrated independently to cosine 0.04 and rejects three genuine held-out labels, compared with four for Giant. P2 rejects all 50 genuine held-out secondary labels and loses quality on thin or occluded objects. P1 retains 685 additional background-reference pixels on the primary post-dilation cohort compared with P5, while avoiding its 192 genuine raw foreground pixel removals.

P1's measured filtering cost is 2.96 s across 147 boxes, versus 174.62 s for fresh P5. Its projected 64.40 hours represents 4.40× acceleration against the fresh P5 run and 4.92× against the prior production checkpoint. Projected peak storage is 199.93 GB, leaving 588.33 GiB on the destination. P1–P4 satisfy the resource budget estimates and all five satisfy the storage reserve estimate. All five subset extraction audits passed. Resource extrapolation remains sensitive to the fragmented-component tail and hardware conditions.

## Recommendation for review

**Recommend P1 (C0 + D_adapt)** for researcher approval, preserving the full HQ-SAM 2 raw foreground with the existing guarded adaptive radius. Evidence supports the simpler candidate on segmentation quality, genuine foreground preservation and budget. P3 is an alternative for limited geometric rejection if the researcher prioritizes external speck removal. P4 offers a computationally viable semantic alternative with no demonstrated quality advantage in the measured cohorts. The recommendation is provisional pending independent scientific review and explicit approval, including consideration of unrelated foreground and rare critical categories.

The production R3.8 gate remains active. The implementation record, approved preprocessing configuration, production code and resource budget have been preserved. Production dataset extraction and recognition training have not begun. Following approval, apply the appropriate versioned implementation change and relevant production gates before launch.

## Supporting evidence

- [Full experimental report](https://github.com/aashutoshraj521/test-research/blob/b81bb69d6576aa0dab419d838a53258abc260dcb/docs/FOREGROUND_FILTERING_REPORT.md)
- [Final comparison CSV](https://github.com/aashutoshraj521/test-research/blob/b81bb69d6576aa0dab419d838a53258abc260dcb/results/foreground_filtering/final_comparison.csv) · [Paired confidence intervals](https://github.com/aashutoshraj521/test-research/blob/b81bb69d6576aa0dab419d838a53258abc260dcb/results/foreground_filtering/paired_intervals.csv)
- [Per-box runtime and tail latency](https://github.com/aashutoshraj521/test-research/blob/b81bb69d6576aa0dab419d838a53258abc260dcb/results/foreground_filtering/benchmark_boxes.csv) · [Runtime and resource summary](https://github.com/aashutoshraj521/test-research/blob/b81bb69d6576aa0dab419d838a53258abc260dcb/results/foreground_filtering/benchmark_summary.csv)
- [Visual disagreement panels](https://github.com/aashutoshraj521/test-research/tree/b81bb69d6576aa0dab419d838a53258abc260dcb/results/foreground_filtering/visuals) · [Targeted verification](https://github.com/aashutoshraj521/test-research/blob/b81bb69d6576aa0dab419d838a53258abc260dcb/results/foreground_filtering/verification.json)
