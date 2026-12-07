# ImageNet foreground construction · v1.1

**Status** Smoke verification only. No full population counts are available.

ImageNet-BBox copies eligible original CLS-LOC photographs and matching XML bytes. Its source table keys each photograph by stem. The box table keys valid targets by instance ID, and records original ordinal, raw and corrected coordinates, split, WNID and truncation. Original files remain independent of these copies.

ImageNet-Instance-Foreground preserves independent box prompts, native masks and tight RGBA layers. The derived RGB square centres the expanded crop. Always use the aligned mask to distinguish black object pixels from the black background. The master table follows [schema v1.0.0](IMPLEMENTATION_RECORD.md#07--metadata-schema-1-of-3). The final manifest uses integer half-open crop bounds, width, height, canvas side, four padding widths, signed source-to-square offsets dx and dy, foreground and background pixel counts, relative image and mask paths, SHA-256 digests, identities, disposition and version. Only split CSVs define active membership.

These are predicted modal foregrounds. Reference errors, missed fragments, occlusion and mistaken duplicate matches remain possible. Uncertain cases retain flags. Exact source copies spanning partitions are quarantined. The implementation confirms redundant boxes only when original coordinates, corrected geometry, label and nonempty final masks agree exactly. Review other candidates individually. No peer ground truth is assumed.

Keep all images, derivatives, contact sheets and sample-level tables local. Original ImageNet access and usage terms apply. No downstream training or evaluation is included.
