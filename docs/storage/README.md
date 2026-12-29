# Storage and input audit, 8 December 2026

[Regression](regression.json) compares the same five photographs and seven objects. Every RGB array, decoded mask and all 51 shared metadata fields matched. A multi-component replay matched all six historical mask and RGBA outputs, embeddings and final RGB. The two run trees including reports and SQLite, excluding passed.json and regression.json, fell from 5,034,939 to 2,567,216 bytes. The 49.01% saving applies to this smoke set only.

## Capacity sample

[Measured rates and distributions](sample.json) come from 128 validation sources with 206 prompts. Master seed 42, operation capacity, run v1.2 and stream validation yielded 584151453 for NumPy PCG64. A systematic random start on records sorted by object count capped at four, image area in 50,000-pixel bins, largest box area in 10,000-pixel bins and ID gave 1 to 10 boxes per source. Occupancy and canvas dimensions were measured after inference, spanning 2.882% to 91.322% and 31 to 1,337 pixels. Exact IDs are local at acquisition/capacity-v1.2/selection.json with digest in sample.json. Temporary measurement files were removed.

| Sample category | Bytes |
| --- | ---: |
| Original JPEGs | 15,840,941 |
| XML | 79,839 |
| RGB PNGs | 14,944,207 |
| Compressed mask column | 174,786 |
| Other metadata and reports | 1,659,366 |
| SQLite after compaction | 1,994,752 |
| Total logical | 34,693,891 |
| Total rounded to 4,096-byte clusters | 35,885,056 |
| Temporary input copies | 15,920,780 |
| Peak observed SQLite | 4,677,632 |
| Peak observed logical / rounded | 55,128,246 / 57,016,320 |

Peak samples every 150 ms can miss short spikes. Cluster rounding estimates allocation and excludes filesystem internals. Raw packed masks occupied 2,509,839 bytes before Parquet compression. Peak rows are overlapping observations.

## Reconciled Phase 1 annotation inventory & production storage capacity (8 December 2026)

Complete offline annotation inventory ([candidates summary](candidates_summary.json), [1,000-class distribution](class_distribution.csv), [storage estimate](STORAGE_ESTIMATE.json)) replaced the earlier `544,546 * 1.60954` provisional training proxy with exact counts measured across all official ILSVRC2012 CLS-LOC XMLs and devkit metadata:

| Split | Total XMLs | Candidate eligible images | Excluded images | Valid candidate boxes | Boxes / eligible image | Rejected objects | Represented WNIDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train (`ILSVRC2012_bbox_train_v2.tar.gz`) | 544,546 | 523,966 | 20,580 (`19,956` `NO_VALID_TARGET`, `624` `XML_ID_MISMATCH`) | 593,173 | 1.13208 | 21,439 (`21,439` mismatched labels, `0` invalid boxes) | 1,000 / 1,000 |
| Validation (`ILSVRC2012_bbox_val_v3.tgz`) | 50,000 | 50,000 | 0 | 80,477 | 1.60954 | 0 | 1,000 / 1,000 |
| **Combined baseline** | **594,546** | **573,966** | **20,580** | **673,650** | **1.17368** | **21,439** | **1,000 / 1,000** |

Devkit verification confirmed `1,000` unique WNIDs (`1..1000`) in `meta.mat` and `50,000` ordered 1-based class IDs (`ILSVRC2012_val_00000001`..`ILSVRC2012_val_00050000`) in `ILSVRC2012_validation_ground_truth.txt`. Final source eligibility still requires JPEG decoding, EXIF orientation checks, and coordinate projection during Phase 2 construction.

### Itemized retained storage & peak simultaneous disk usage (`low_localized.streaming_classwise`)

Using the 128-source / 206-instance empirical rates from [sample.json](sample.json) and the reconciled `573,966` source / `673,650` box counts (decimal GB / binary GiB; `HDD` free space measured at `986,521,346,048` bytes = `986.52 GB` / `918.77 GiB`):

| Category | Bytes | Decimal GB | Role |
| --- | ---: | ---: | --- |
| Eligible source JPEGs (`ImageNet-BBox`) | 71,032,512,047 | 71.03 GB | Retained |
| XML annotations (`ImageNet-BBox`) | 358,006,808 | 0.36 GB | Retained |
| Centred final RGB PNGs (`ImageNet-Instance-Foreground`) | 48,869,733,231 | 48.87 GB | Retained |
| Bit-packed Zstd Parquet mask column (`metadata.parquet`) | 571,575,674 | 0.57 GB | Retained |
| Other metadata, Parquet manifests, & QC records | 7,441,627,889 | 7.44 GB | Retained |
| Compacted `state.sqlite` + NTFS MFT & cluster slack | 7,694,898,864 | 7.69 GB | Retained (`2,098,891,440` + `1,865,335,808` + `3,730,671,616`) |
| **Final steady-state permanent storage** | **135,968,354,513** | **135.97 GB** | **126.63 GiB** (`91.89%` saved vs v1.1 `1.68 TB` naive) |
| Required new image downloads (`img_train` + replacement `img_val`) | 154,642,401,280 | 154.64 GB | Transient archive staging (`147,897,477,120` + `6,744,924,160`) |
| Classwise streaming extraction buffer | 2,100,000,000 | 2.10 GB | Transient (`155.10 GB` if full unpacking) |
| Transient SQLite mask BLOBs & `VACUUM` overhead | 12,358,315,241 | 12.36 GB | Transient (`10,259,423,801` + `2,098,891,440`) |
| 15% safety allowance | 20,395,253,177 | 20.40 GB | Buffer |
| **Peak simultaneous disk usage on `HDD` (streaming)** | **325,464,324,211** | **325.46 GB** | **303.11 GiB** (fits `HDD` with `661.06 GB` / `615.66 GiB` margin) |

- Existing local inputs across volumes total `7,862,603,701` bytes (`23,429,997` bytes already on `HDD` for `ILSVRC2012_devkit_t12.tar.gz` and `ILSVRC2012_bbox_train_v2.tar.gz`, plus `7,839,173,704` bytes on the historical input volume for the damaged validation tar, `ILSVRC2012_bbox_val_v3.tgz`, and `7,961` cached validation JPEGs). Peak total across volumes is `333,326,927,912` bytes (`333.33 GB`).
- Sensitivity scenarios also fit on `HDD`: full extraction of `low_localized` peaks at `478,464,324,211` bytes (`478.46 GB`); the all-`1,331,167`-image `high_upper_bound` stress case requires `361,100,723,602` bytes (`361.10 GB`) steady-state, `610,899,024,846` bytes (`610.90 GB`) streaming peak, or `763,899,024,846` bytes (`763.90 GB`) full-extraction peak.

### Superseded provisional estimate (pre-inventory, 8 December 2026)

Decimal GB. Validation XML provisionally gives 50,000 sources and 80,477 boxes using XML labels. Training annotations are absent. The reference scenario assumes 544,546 training sources and validation density of 1.60954 boxes per image. Training class mix, JPEG size, occupancy, duplicate rates and review volume can differ. This single systematic sample supplies no population confidence interval.

The estimator projects 73.58 GB original images, 0.37 GB XML, 69.42 GB RGB, 0.81 GB masks, 7.71 GB other records and fixed overhead, plus about 9.39 GB for steady SQLite and filesystem costs, totaling about 161.28 GB. The incremental streaming peak of 352.86 GB includes about 147.92 GB new archives, 2.10 GB working space, 17.37 GB transient database allowance and 24.19 GB safety margin. Existing local inputs are already reflected in free space. Full unpacking would raise this peak to 505.86 GB. The all-images stress scenario gives 604.18 GB streaming. Add about 6.75 GB for a new validation archive to each scenario. D had 986.56 GB free and C had 790.08 GB free. Recheck after inventory and before building. The former 1.68 TB extrapolation is obsolete.

## Validation integrity

All 36,149 extracted XMLs matched archive entries. ILSVRC2012_bbox_val_v3.tgz contains all 50,000 and matches the [published reference](https://gist.github.com/bebeal/4a8b4130e292cff72354c52c65ea11d9) MD5 f4cd18b5ea29fe6bbea62ec9c20d80f0. Confirm class membership with official labels.

[Local JPEG audit](archive_check.json) found 50,000 members. All 7,961 extracted files matched their corresponding members, which establishes local consistency only. The tar MD5 9eb75d9b484b07f8256dfe6ff9967fa8 differs from [torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/imagenet.py) reference 29b22e2961454d5413ddabcf34fc5622. Eight members failed Pillow identification and RGB decoding. Do not use this archive for production. Preserve it for evidence. Other members underwent file verification, not exhaustive pixel decoding.
