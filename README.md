# osr-research
Impact of noise on model while training

The production pipeline implements independent HQ-SAM 2 box prompts, DINOv2 C2 filtering, guarded adaptive dilation and native-resolution square RGB output. Full dataset construction is pending authorized inputs and storage.

- [Implementation record](docs/IMPLEMENTATION_RECORD.md)
- [Project status](docs/PROJECT_STATUS.md)
- [Change log](docs/CHANGELOG.md)
- [Repository instructions](AGENTS.md)
- [Dataset card and manifest conventions](docs/DATASET_CARD.md)

## Running the pipeline

Use Python 3.12.10 with CUDA 12.8, Git on PATH and the [pinned packages](requirements.txt). The HQ-SAM 2 source must be the sam-hq2 directory of SysCV/sam-hq at e696978d60352dc9a26b12631cd91781502c6546. Both checkpoint hashes are enforced. Run from this checkout.

Copy [the configuration](configs/production.yaml) outside the checkout. Set paths to authorized extracted train/WNID/*.JPEG, flat validation/*.JPEG, recursive train and validation XML directories, devkit data, model source, weights and a dedicated external output root. Use the same file for smoke and production. Smoke uses a local audited CSV with image_id and wnid and explicitly listed JPEG stems. Its timm class indices are diagnostic only. Production uses one-based official devkit IDs and validation ground truth.

```powershell
python -m unittest discover -s tests -v
python src/build.py --config D:/osr.yaml --smoke
python src/build.py --config D:/osr.yaml
```

Use one writer. The smoke run writes under smoke-v1.1. The full run checks projected space, expected counts and input structure. Validate archive provenance and annotation completeness before launching. The estimate extrapolates the eligible smoke sample with 25% overhead and may be inaccurate. Keep additional space for extracted originals and working files.

Repeat the same command to resume. SQLite retains source and instance records. Artifact hashes are checked before reuse and reports are rebuilt. Use a fresh destination after changing code, configuration, environment, inputs or mappings. Keep inputs immutable. Capture stderr for decoder and deterministic-kernel warnings. Consult reports, quality_control and split lists before use. No automatic redistribution.
