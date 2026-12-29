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
~~~

## Verified study and new builds

Use only C: and the external workspace at C:/OSR-Training/. The study reads study/dataset.json, the verified v1.3-c0 dataset and the acquisition copies. Use runs/ for checkpoints and logs. The signed study YAML and recorded source paths are provenance. The [experiment plan](docs/EXPERIMENT_PLAN.md) governs the 30-run queue. Launch requires separate researcher authorization.

The approved v1.3 production run completed on 27 December 2026. See the [dataset card](docs/DATASET_CARD.md) and [production results](docs/PROJECT_STATUS.md#c0--d_adapt-production-complete-and-verified-2026-12-27).

For a separately authorized construction, copy configs/production.yaml to a new local YAML outside Git. Set its null destination to a fresh absolute directory under C:/OSR-Training/builds/. Use the pinned HQ-SAM 2 source under .cache/sam-hq, the checkpoint under checkpoints and the five smoke JPEGs, XMLs and label CSV under data. Set $buildConfig to the local YAML and $buildRoot to its destination. Run the checks in order from the checkout root.

~~~powershell
& $py -B src/build.py --config $buildConfig --estimate-storage
& $py -B src/build.py --config $buildConfig --smoke
& $py -B scripts/regression.py --config $buildConfig
& $py -B scripts/verify_constructed_datasets.py --config $buildConfig --smoke --full-pixel-check
& $py -B scripts/build_supervisor.py verify --config $buildConfig --root $buildRoot --no-scheduler --json
~~~

Use a single writer and the same configuration to resume an incomplete build. The [build supervisor](docs/BUILD_SUPERVISOR.md) requires matching smoke evidence. The [acquisition runbook](docs/DOWNLOADS.md) describes the verified inputs.

## Post-training OSR scoring

Use the [OSR scoring runbook](docs/models/OSR_SCORING.md) for eight frozen-classifier methods across all six recognition architectures. Recognition training and scoring require the remaining approvals in the [experiment plan](docs/EXPERIMENT_PLAN.md). The [implementation audit](docs/OSR_IMPLEMENTATION_AUDIT.md) records static checks and the deferred real-feature verification.
