# osr-research
ImageNet-1K instance foreground construction, v1.2

The v1.2 builder implements independent HQ-SAM 2 box prompts, DINOv2 C2 filtering, guarded adaptive dilation and legacy square RGB serialization. The approved rectangular reader and dynamic ResNet-50 input conditions are documented separately. [Project status](docs/PROJECT_STATUS.md) · [Dynamic preprocessing](docs/RESNET50_DYNAMIC_PREPROCESSING.md)

- [Implementation record](docs/IMPLEMENTATION_RECORD.md)
- [Project status](docs/PROJECT_STATUS.md)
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

Use Python 3.12.10 with CUDA 12.8, Git on PATH and the [pinned packages](requirements.txt). The HQ-SAM 2 source must be the sam-hq2 directory of SysCV/sam-hq at e696978d60352dc9a26b12631cd91781502c6546. Both checkpoint hashes are enforced. Run from this checkout.

See [acquisition and restart instructions](docs/DOWNLOADS.md), [storage evidence](docs/storage/README.md) and the [Arrow contract](configs/METADATA_SCHEMA.json). Keep all data, weights and credentials outside Git.

~~~powershell
python -m unittest discover -s tests -v
python src/build.py --estimate-storage
python src/build.py --smoke
python scripts/regression.py
~~~

Smoke uses five validation images, an audited CSV and local XML. Class indices are diagnostic only. Compare smoke-v1.2 to preserved smoke-v1.1 under the same destination. For temporary diagnostic regeneration substitute a real instance ID below.

~~~powershell
python src/build.py --smoke --diagnose-instance ID --diagnose-out D:/OSR-Diagnostics
~~~

Acquisition of required CLS-LOC inputs is authorized across phases. After acquisition and [inventory verification](docs/DOWNLOADS.md), use one external configuration throughout. Production uses official one-based devkit IDs and validation labels.

~~~powershell
python src/build.py --config D:/osr.yaml --smoke
python scripts/regression.py --config D:/osr.yaml
python src/build.py --config D:/osr.yaml --estimate-storage
python src/build.py --config D:/osr.yaml
~~~

Use one writer. Repeat the same build command to resume. SQLite tracks sources and instances. The pipeline validates PNGs and packed masks, rehydrates compacted records from Parquet and rebuilds reports. Use a fresh destination for changed inputs, configuration, pipeline code or environment. Inspect warnings, audit results, duplicate candidates and active split lists before use.

## Post-training OSR scoring

Use the [OSR scoring runbook](docs/models/OSR_SCORING.md) for eight frozen-classifier methods across all six recognition architectures. The reference configuration keeps production disabled while the project acquires and verifies canonical ImageNet data. The [implementation audit](docs/OSR_IMPLEMENTATION_AUDIT.md) records static checks and the deferred real-feature verification.
