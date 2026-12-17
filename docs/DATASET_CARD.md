# ImageNet foreground construction · v1.2

**Status** Smoke regression and a validation capacity sample completed. No full population counts are available.

ImageNet-BBox copies eligible original CLS-LOC photographs and matching XML bytes. Its source table keys each photograph by stem. The box table keys valid targets by instance ID, and records original ordinal, raw and corrected coordinates, split, WNID and truncation. Original files remain independent of these copies.

ImageNet-Instance-Foreground stores one native-scale centred RGB PNG per nonempty result under images by split and WNID. The aligned Boolean mask is packed losslessly in annotations/metadata.parquet under [schema 1.2.0](../configs/METADATA_SCHEMA.json). Use storage.load_final_sample(foreground_root, instance_id) with src on PYTHONPATH to obtain RGB, mask and row. Preserve genuinely black foreground using mask membership. Recover the native expanded mask using crop bounds, padding and source dimensions. Empty masks retain rejection records. Only split CSVs define active membership.

Raw masks, filtered layers, RGBA crops and DINOv2 embeddings are transient. See [diagnostic regeneration](../README.md) and [sample limitations](storage/README.md). All five canonical ILSVRC2012 CLS-LOC inputs (including the replacement validation JPEG archive and the complete training JPEG archive) passed verification, full archive/annotation audit, and input inventory finalization (`D:/osr.yaml`). See the [dataset verification report](DATASET_VERIFICATION_REPORT.md) for audited archive statistics and remaining pre-construction approval gates.

These are predicted modal foregrounds. Reference errors, missed fragments, occlusion and mistaken duplicate matches remain possible. Uncertain cases retain flags. Exact source copies spanning partitions are quarantined. The implementation confirms redundant boxes only when original coordinates, corrected geometry, label and nonempty final masks agree exactly. Review other candidates individually. No peer ground truth is assumed.

Keep all images, derivatives, contact sheets and sample-level tables local. Original ImageNet access and usage terms apply. No downstream training or evaluation is included.
