# osr-research
ImageNet-1K instance foreground construction, v1.3 (`C0 + D_adapt`)

The v1.3 builder implements independent HQ-SAM 2 box prompts, `C0` all-component pass-through (`filtered_mask == raw_mask`, zero DINOv2 during extraction), guarded adaptive dilation (`D_adapt`), and native tight rectangular RGB + `packbits_v1` mask serialization (`schema_version = "1.3.0"`, `preprocessing_version = "1.3"`), while preserving read compatibility with historical `1.2.0` / `C2` baselines. The approved dynamic ResNet-50 `E1`–`E5` input conditions and six recognition architectures are documented separately. [Project status](docs/PROJECT_STATUS.md) · [Bug tracker](docs/BUG_TRACKER.md) · [Dynamic preprocessing](docs/RESNET50_DYNAMIC_PREPROCESSING.md)

- [Implementation record](docs/IMPLEMENTATION_RECORD.md)
- [Project status](docs/PROJECT_STATUS.md)
- [Centralized bug tracker](docs/BUG_TRACKER.md)
- [Build supervisor runbook](docs/BUILD_SUPERVISOR.md)
- [Six-architecture integration and dataset-independent readiness audit](docs/ARCHITECTURE_INTEGRATION_AUDIT.md)
- [Change log](docs/CHANGELOG.md)
- [Repository instructions](AGENTS.md)
- [Dataset card and manifest conventions](docs/DATASET_CARD.md)
- [ConvNeXt V2-Base and FCMAE training on Windows](docs/models/CONVNEXTV2.md)
- [Standard ViT training and evaluation](docs/STANDARD_VIT_TRAINING_PROTOCOL.md)
- [Standard ViT verification](docs/STANDARD_VIT_VERIFICATION_REPORT.md)
- [Hiera-Base supervised training and verification](docs/models/HIERA.md)
- [DINOv3 SSL, Gram and linear probe](docs/models/DINOV3.md)
- [ResNet-50 supervised training](docs/models/RESNET50.md)
- [SigLIP 2 paired fine-tuning and pretrained evaluation](docs/models/SIGLIP2.md)

## Running the pipeline

Use Python 3.12.10 with CUDA 12.8, Git on PATH and the [pinned packages](requirements.txt). The HQ-SAM 2 source must be the `sam-hq2` directory of `SysCV/sam-hq` at `e696978d60352dc9a26b12631cd91781502c6546`. Active `C0 + D_adapt` extraction verifies and loads only the pinned HQ-SAM 2 checkpoint (`sam2.1_hq_hiera_large.pt`) and never instantiates or hashes DINOv2 (historical `C2` weights remain on disk for legacy compatibility only). Run from this checkout.

See [acquisition and restart instructions](docs/DOWNLOADS.md), [storage evidence](docs/storage/README.md) and the [Arrow contract](configs/METADATA_SCHEMA.json). Keep all data, weights and credentials outside Git.

~~~powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt -r requirements-osr.txt -r requirements-siglip2.txt
& $py -B scripts/run_study.py --validate
$env:PYTHONPATH = "src;tests"
& $py -B -m unittest discover -s tests -v
& $py -B src/build.py --config configs/production.yaml --estimate-storage
& $py -B src/build.py --config configs/production.yaml --smoke
& $py -B scripts/regression.py --config configs/production.yaml
~~~

The extraction template expects the pinned HQ-SAM 2 checkout under `.cache/sam-hq`, the checkpoint under `checkpoints`, and the five smoke JPEGs, XMLs and label CSV under `data`. Use the verified NVMe acquisition copy. The historical smoke output is at `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0`. Class indices are diagnostic only. Method-aware C0 regression verifies SAM determinism against `D:/OSR-Datasets-v1.3/smoke-v1.3`, `raw_mask == filtered_mask`, `D_adapt` expansion, `packbits_v1` masks, tight-rect RGB fidelity, and zero DINOv2. For temporary diagnostic regeneration substitute a real instance ID below.

~~~powershell
& $py -B src/build.py --config configs/production.yaml --smoke --diagnose-instance ID --diagnose-out D:/OSR-Diagnostics
~~~

The approved v1.3 production run completed on 27 December 2026. The [build supervisor](docs/BUILD_SUPERVISOR.md) confirmed the construction checksums, independent full-pixel verification and descriptive geometry. The [dataset card](docs/DATASET_CARD.md) describes the saved data. See the [production results](docs/PROJECT_STATUS.md#c0--d_adapt-production-complete-and-verified-2026-12-27) for counts, dispositions, resources and geometry. The commands below use the current extraction template. For a new build, first select a fresh destination in a local configuration copy. The signed study YAML is reserved for provenance.

~~~powershell
& $py -B scripts/verify_constructed_datasets.py --config configs/production.yaml --smoke --full-pixel-check
& $py -B scripts/benchmark_v13.py --config configs/production.yaml --output D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json
& $py -B scripts/qc_sample_v13.py --config configs/production.yaml --output-dir D:/OSR-Datasets-v1.3-c0-analysis/qc_sample
& $py -B scripts/build_supervisor.py verify --config configs/production.yaml --no-scheduler --json
~~~

Use one writer. Repeat the same build command to resume. SQLite tracks sources and instances. The pipeline validates PNGs and packed masks, rehydrates compacted records from Parquet and rebuilds reports. Use a fresh destination for changed inputs, configuration, pipeline code or environment. Inspect warnings, audit results, duplicate candidates and active split lists before use.

## Post-training OSR scoring

Use the [OSR scoring runbook](docs/models/OSR_SCORING.md) for eight frozen-classifier methods across all six recognition architectures. Recognition training and scoring require the remaining approvals in the [experiment plan](docs/EXPERIMENT_PLAN.md). The [implementation audit](docs/OSR_IMPLEMENTATION_AUDIT.md) records static checks and the deferred real-feature verification.
