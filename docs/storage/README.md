# Storage and input audit, 8 December 2026

[Regression](regression.json) compares the same five photographs and seven objects. Every RGB array, decoded mask and all 51 shared metadata fields matched. A multi-component replay matched all six historical mask and RGBA outputs, embeddings and final RGB. The two run trees including reports and SQLite, excluding passed.json and regression.json, fell from 5,034,939 to 2,567,216 bytes. The 49.01% saving applies to this smoke set only.

## Capacity sample

[Measured rates and distributions](sample.json) come from 128 validation sources with 206 prompts. Master seed 42, operation capacity, run v1.2 and stream validation yielded 584151453 for NumPy PCG64. A systematic random start on records sorted by object count capped at four, image area in 50,000-pixel bins, largest box area in 10,000-pixel bins and ID gave 1 to 10 boxes per source. Occupancy and canvas dimensions were measured after inference, spanning 2.882% to 91.322% and 31 to 1,337 pixels. Exact IDs are local at D:/OSR-Datasets/capacity-v1.2/selection.json with digest in sample.json. Temporary measurement files were removed.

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

## Production scenarios

Decimal GB. Validation XML provisionally gives 50,000 sources and 80,477 boxes using XML labels. Training annotations are absent. The reference scenario assumes 544,546 training sources and validation density of 1.60954 boxes per image. Training class mix, JPEG size, occupancy, duplicate rates and review volume can differ. This single systematic sample supplies no population confidence interval.

The estimator projects 73.58 GB original images, 0.37 GB XML, 69.42 GB RGB, 0.81 GB masks, 7.71 GB other records and fixed overhead, plus about 9.39 GB for steady SQLite and filesystem costs, totaling about 161.28 GB. The incremental streaming peak of 352.86 GB includes about 147.92 GB new archives, 2.10 GB working space, 17.37 GB transient database allowance and 24.19 GB safety margin. Existing local inputs are already reflected in free space. Full unpacking would raise this peak to 505.86 GB. The all-images stress scenario gives 604.18 GB streaming. Add about 6.75 GB for a new validation archive to each scenario. D had 986.56 GB free and C had 790.08 GB free. Recheck after inventory and before building. The former 1.68 TB extrapolation is obsolete.

## Validation integrity

All 36,149 extracted XMLs matched archive entries. ILSVRC2012_bbox_val_v3.tgz contains all 50,000 and matches the [published reference](https://gist.github.com/bebeal/4a8b4130e292cff72354c52c65ea11d9) MD5 f4cd18b5ea29fe6bbea62ec9c20d80f0. Confirm class membership with official labels.

[Local JPEG audit](archive_check.json) found 50,000 members. All 7,961 extracted files matched their corresponding members, which establishes local consistency only. The tar MD5 9eb75d9b484b07f8256dfe6ff9967fa8 differs from [torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/imagenet.py) reference 29b22e2961454d5413ddabcf34fc5622. Eight members failed Pillow identification and RGB decoding. Do not use this archive for production. Preserve it for evidence. Other members underwent file verification, not exhaustive pixel decoding.
