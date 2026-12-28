# ViT-B/16 Two-Stage Supervised Contrastive Learning (SupCon)

Physical batch calibration remains pending verified dataset construction, NVMe relocation and GPU availability. See the [hardware profile](../HARDWARE_PROFILE.md) and [stage-by-stage calibration plan](../BATCH_SIZE_CALIBRATION.md) for the current recipe values and measurement gates.

Runbook for the **sole active** ViT-B/16 training pipeline: two-stage Supervised Contrastive Learning (`VIT-E1`–`VIT-E5`, migrated from `VIT-SUPCON-ORIGINAL`/`VIT-SUPCON-FOREGROUND`). Standalone cross-entropy ViT (`VIT-E01`/`VIT-E02`, `scripts/standard_vit.py`, `configs/standard_vit.json`), `VIT-F01`/`VIT-F02`, and `VIT-BENCHMARK` were removed on `2026-12-23`. All five `E1`–`E5` runtime adapters (`dynamic_img_size=True`, `DynamicSupConTwoViewDataset`, `ClassBalancedBucketBatchSampler`, `--bucket-bank`, `--noise-atlas`) are implemented and CPU-verified (`src/experiments/adapters.py`); GPU verification, finalized dataset artifacts, and stage approvals remain pending. Use [`scripts/run_study.py`](../../scripts/run_study.py) and [`scripts/evaluate_study.py`](../../scripts/evaluate_study.py) for unified lifecycle orchestration.

Reference: Khosla et al., *Supervised Contrastive Learning*, NeurIPS 2020 — https://arxiv.org/abs/2004.11362

## 1. Architecture and Data Flow

```text
Stage 1 (SupCon representation learning — encoder + projection head only):
  Image (B exposures)
    ├─ view_1 (seed stream "view_1") ─┐
    └─ view_2 (seed stream "view_2") ─┴─► 2B views [2B, 3, 224, 224]
                                          │
                                          ▼
                            ViT-B/16 Encoder (random init, patch 16×16,
                            196 spatial tokens + 1 CLS, learned pos embed,
                            dim=768, depth=12, heads=12, MLP=3072)
                                          │
                                          ▼
                            cls_features [2B, 768]   (kept separate!)
                                          │
                                          ▼
                       ViTSupConProjectionHead
                       768 → Linear(768) → ReLU → Linear(128) → L2 norm (FP32)
                                          │
                                          ▼
                            projection [2B, 128]
                                          │
                                          ▼
                     Canonical Two-View SupCon Loss (FP32, τ = 0.1)
                     Self excluded from P(i) and A(i); NO CE loss

Stage 2 (Frozen-backbone linear classification — projection head removed):
  Verified Stage 1 encoder checkpoint (frozen, requires_grad=False, always .eval())
    └─ Image [B, 3, 224, 224] ─► cls_features [B, 768] ─► Linear(768, K) ─► raw logits [B, K]
                                                                 │
                                                                 ▼
                                                Hard-label CE (known classes K)
                                                OSR scoring S01–S08 (COSTARR uses 768-D CLS)
```

## 2. Profiles and Isolation

| Profile | Dataset | Image condition | Training strategy | Status |
| --- | --- | --- | --- | --- |
| `VIT-E1` | `ImageNet-BBox` | `original` (`224×224` letterbox, distinct from `E2`) | `supcon_two_stage` | Implemented & CPU-verified; GPU/data/approvals pending |
| `VIT-E2` | `ImageNet-BBox` | `original` (stride-16 bucketed aspect-preserved) | `supcon_two_stage` | Implemented & CPU-verified (`--bucket-bank`); GPU/data/approvals pending |
| `VIT-E3` | `ImageNet-BBox` | `tight_rect` (stride-16 natural local bg) | `supcon_two_stage` | Implemented & CPU-verified (`--bucket-bank`); GPU/data/approvals pending |
| `VIT-E4` | `ImageNet-Instance-Foreground` | `foreground` (stride-16 matched to `E3`/`E5`) | `supcon_two_stage` | Implemented & CPU-verified (`--bucket-bank`); GPU/data/approvals pending |
| `VIT-E5` | `ImageNet-Instance-Foreground` | `noise` (stride-16 fixed WNID atlas; `selection_condition` eval) | `supcon_two_stage` | Implemented & CPU-verified (`--bucket-bank`, `--noise-atlas`); GPU/data/approvals pending |

Configuration: [`configs/vit_supcon.json`](../../configs/vit_supcon.json) and [`configs/vit_supcon_recipe.template.json`](../../configs/vit_supcon_recipe.template.json) (intentionally contains `null` placeholders until the researcher approves final training hyperparameters).

## 3. SupCon Objective (`src/vit_supcon/loss.py`)

For normalized embeddings $z_i \in \mathbb{R}^{128}$ across $2B$ views:

$$\mathcal{L}_i = -\frac{1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{a \in A(i)} \exp(z_i \cdot z_a / \tau)}$$

- Anchor $i$ is excluded from both positives $P(i)$ and denominator $A(i)$.
- Both views of the same sample and other same-class samples form $P(i)$; different known classes form negatives.
- Initial reference temperature: $\tau = 0.1$ (configurable; not experimentally tuned).
- Similarity matrix, masking, and log-sum-exp run strictly in FP32 even under AMP autocast.
- Fails closed on nonpositive/nonfinite $\tau$, nonfinite or unnormalized embeddings, negative/unknown labels, missing positives, or batches without negative classes. Never substitutes cross-entropy.

## 4. Matched Two-View Augmentation and Class-Balanced Sampler

- **Reference augmentation (`augmentation_policy: "reference"`)**: Retains the approved aspect-preserving 224 × 224 `letterbox`, RGB normalization, and independent seeded horizontal flips (`stream="view_1"` and `stream="view_2"` derived via SHA-256 seed derivation v1 with `master_seed: 42`). No destructive random cropping. No augmented images saved to disk. Original and foreground conditions are NEVER combined as positive views.
- **Candidate strong augmentations (`augmentation_policy: "candidate_strong"`)**: Optional `color_jitter`, `grayscale_probability`, mild `rotation_degrees` (≤ 30°), and mild `translate_fraction` (≤ 0.15) are exposed strictly behind explicit recipe flags and disabled by default (`enabled: false`).
- **Class-balanced batch sampler (`src/vit_supcon/data.py`)**:
  - Initial reference: `classes_per_batch = 8`, `samples_per_class = 4` → `B = 32` source exposures → `2B = 64` contrastive views → `64 × 64` similarity matrix.
  - Prioritizes distinct `source_image_id` entries within each class before reusing multiple instances from the same source.
  - Identical `paired_run` + `epoch` yield identical sample-ID schedules across `VIT-E1` and `VIT-E4`.
  - Records exact telemetry per epoch: distinct classes per batch, min/max/mean positives & negatives per anchor, independent source images per batch, repeated-source exposures, rare-class shortfalls, tail batches, dropped sample IDs, total exposures, and `plan_sha256`.
  - Default `rare_class_policy = "report_and_fail"` refuses silent oversampling; `"allow_partial_no_oversample"` explicitly logs shortfalls without repeating samples.
  - **Batch-size distinction**: `physical_contrastive_batch_size` (`B`) and `physical_contrastive_views` (`2B`) are always logged separately from `effective_optimizer_batch_size` (`B × accumulation`), with `accumulation_expands_similarity_matrix: false`.

## 5. Stage 2 Frozen Linear Probe and OSR Integration

- Verifies completed Stage 1 checkpoint SHA-256, provenance, and encoder tensor digest before loading; rejects incomplete or mismatched Stage 1 runs.
- Strips projection head from the classification path, freezes every encoder parameter (`requires_grad=False`), keeps encoder in `.eval()` mode throughout Stage 2, and verifies bit-identical encoder weights before and after every epoch.
- Initializes a shared `Linear(768, K)` head (`initial_classifier.pt`) where `K` comes strictly from the approved known-class mapping.
- Checkpoint selection uses `known_validation` top-1 (ties → earliest epoch). Unknown test labels never influence training, selection, or calibration.
- **OSR scoring (`S01`–`S08`)**: Primary `features` export emits native **768-D CLS** (`model_id = "vit_base_patch16_224"`, `normalization = "cls_final_layer_norm"`) compatible with existing `src/osr/` (`mls`, `energy`, `gaussian`, `mahalanobis`, `gmm`, `costarr`, `euclidean`, `cosine`) without modification. The 128-D projection embedding is exported ONLY via the separate `projection-features` diagnostic command (`diagnostic_only=True`, `raw_logits_available=False`, `costarr_compatible=False`) and can never be mixed with 768-D CLS or fed to COSTARR.

## 6. Checkpointing and Interruption Recovery

- Run namespace: `<run-root>/vit_supcon/scratch/trial-<NNN>/<profile>/{stage1,stage2}/`.
- Stage 1 and Stage 2 maintain independent atomic `epoch-XXXXXX.pt` checkpoints, `progress.json`, `registry.json`, and `writer.lock` files.
- Every checkpoint records model state, optimizer/scheduler/scaler state, RNG and sampler state (including `plan_sha256`), epoch/step counters, initial-parameter digests, recipe/split/cohort/dataset digests, commit SHA, and runtime versions. Stage 2 checkpoints additionally bind `parent_stage1` (`checkpoint_sha256`, `epoch`, `global_step`, `encoder_tensor_sha256`, `stage1_run_sha256`).

## 7. Future Production Commands (Guarded — Do Not Run During Active Dataset Build)

```powershell
$py = '.\.venv\Scripts\python.exe'
$study = 'C:/OSR-Training/study'
$recipe = "$study/approved-vit-supcon-recipe.json"
$runRoot = "$study/runs"
$results = "$study/evaluations/vit-supcon"
$dataArgs = @('--data', "$study/dataset.json", '--receipt', "C:/OSR-Training/v1.3-c0/dataset-receipt.json")

# 1. Validate config & data
& $py -B scripts/vit_supcon.py validate-config --recipe $recipe
& $py -B scripts/vit_supcon.py validate-data @dataArgs

# 2. Initialize shared Stage 1 & Stage 2 states once per trial
& $py -B scripts/vit_supcon.py initialize @dataArgs --profile VIT-E1 --trial 0 --run-root $runRoot --recipe $recipe

# 3. Check readiness (both profiles)
& $py -B scripts/vit_supcon.py check-readiness @dataArgs --profile VIT-E1 --trial 0 --run-root $runRoot --recipe $recipe --resources "$study/resources.json" --approval "$study/approval.json" --approval-sha256 '<sha256>' --annotation-policy "$study/annotation-policy.md" --initial-stage1-sha256 '<s1_sha>' --initial-classifier-sha256 '<s2_sha>'

# 4. Stage 1 & Stage 2 (require separate researcher --authorize-training)
& $py -B scripts/vit_supcon.py train-stage1 @dataArgs --profile VIT-E1 --trial 0 --run-root $runRoot --recipe $recipe --resources "$study/resources.json" --approval "$study/approval.json" --approval-sha256 '<sha256>' --annotation-policy "$study/annotation-policy.md" --initial-stage1-sha256 '<s1_sha>' --initial-classifier-sha256 '<s2_sha>' --authorize-training
& $py -B scripts/vit_supcon.py resume-stage1 ... --authorize-training
& $py -B scripts/vit_supcon.py train-stage2 ... --authorize-training
& $py -B scripts/vit_supcon.py resume-stage2 ... --authorize-training

# 5. Export 768-D CLS features for S01–S08 / COSTARR (and optional 128-D diagnostic)
& $py -B scripts/vit_supcon.py features @dataArgs --profile VIT-E1 --trial 0 --run-root $runRoot --condition original --partition known_train --classifier-parameters "$study/scoring/vit-supcon-orig/classifier.zip" --output "$study/scoring/vit-supcon-orig/original-known_train.parquet"
& $py -B scripts/vit_supcon.py projection-features @dataArgs --profile VIT-E1 --trial 0 --run-root $runRoot --condition original --partition known_test --output "$study/scoring/vit-supcon-orig/proj128-original-known_test.pt"

# 6. Four-cell cross-evaluation & summary
& $py -B scripts/vit_supcon.py cross-evaluate @dataArgs --trial 0 --run-root $runRoot --output $results --semantic --projection pca
& $py -B scripts/vit_supcon.py summarize --evaluations $results --trials 0 --output "$results/summary.json"
# After future authorized repeats 2 and 3 (reserved seeds 43, 44): --trials 0 1 2
```

## 8. Proposed Pilot Optimization Policy & Pending Approvals

- **Pilot candidate recipe (unverified — [`configs/recipes/vit_supcon_pilot.json`](../../configs/recipes/vit_supcon_pilot.json), registry [`configs/optimization_policies.json`](../../configs/optimization_policies.json))**:
  - **Stage 1 (SupCon)**: Reference effective optimizer batch `128` via `accumulation = 4` over physical class-balanced batch `8 × 4 = 32` exposures (`64` views, `64 × 64` similarity matrix — accumulation **never** expands the similarity matrix); peak LR `2.5e-4` (bounded pilot sweep `{1.25e-4, 2.5e-4, 5.0e-4}`), `min_lr = 1%` (`2.5e-6`), AdamW betas `(0.9, 0.999)`, WD `0.05`, ~10% linear warmup. Optional experimental `adamw_progressive_sqrt_v1` alters **accumulation/effective optimizer batch only**, never the physical contrastive batch or similarity matrix, and keeps `betas`/`eps` fixed (not theoretically equivalent to Malladi et al., NeurIPS 2022).
  - **Stage 2 (Frozen linear probe `Linear(768, K)`)**: Reference batch `128`, peak LR `1e-3` (bounded sweep `{5e-4, 1e-3, 2e-3}`), `min_lr = 1%` (`1e-5`), AdamW betas `(0.9, 0.999)`, WD `0.0`, ~5% linear warmup.
  - Null template [`configs/vit_supcon_recipe.template.json`](../../configs/vit_supcon_recipe.template.json) remains preserved fail-closed; pilot `epochs`, `warmup_updates`, `workers`, and `precision` are provisional placeholders requiring recomputation from finalized `N` and GPU VRAM assessment.
- Final Stage 1 & Stage 2 epochs, learning rates, weight decay, warmup, gradient clipping, AMP precision, physical contrastive batch size (subject to GPU memory & resource assessment), accumulation, and augmentation policy remain **pending researcher approval** after production dataset construction frees the GPU.
- Lower Stage 1 SupCon loss and tighter known-class clusters do **not** establish improved semantic understanding or unknown rejection on their own; evaluate strictly via held-out AUOSCR/AUROC/TNR@95TPR and controlled background perturbations.
- Annotation-guided foreground evaluation uses privileged localization masks and must be distinguished from deployment on unmodified photographs.
- **Universal single-seed policy (`2026-12-23`)**: `configs/vit_supcon.json` specifies `master_seed: 42`, **`initial_repeats: 1`**, `minimum_supported_paired_trials: 3`, and `reserved_additional_repeat_seeds: [43, 44]`. Only repeat 1 (trial `0`) runs initially; additional trials require separate researcher authorization.
