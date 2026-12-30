# Production training evidence

All six recognition CLIs require explicit launch authorization and verified, researcher-approved inputs before optimization. The ViT and Hiera runbooks retain their dedicated readiness commands and resource evidence. Use this contract for DINOv3, ConvNeXt V2, ResNet-50 and SigLIP 2. [ViT and Hiera protocol](STANDARD_VIT_TRAINING_PROTOCOL.md)

## Canonical data receipt

Use the paired study JSON with `bbox_root`, `foreground_root`, `class_split`, `cohort`, `sampling`, `selection_condition` and `production_config`. The latter points to the effective build YAML used to produce the canonical datasets. Paths in the study JSON resolve relative to the file. Use `matched_instance_exposures` only when the researcher has approved that sampling policy for the reviewed cohort. Physical repetitions of original images follow the selected foreground instances. Choose one approved known-validation view in `selection_condition`.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B scripts/validate_training_data.py --data 'C:/OSR-Training/study/dataset.json' `
    --receipt 'C:/OSR-Training/v1.3-c0/dataset-receipt.json'
~~~

Validation checks canonical archive status and inventory, build fingerprint, schemas, dataset and active membership counts, class mappings, exact source partition separation, annotated known-only training, and selected image and XML digests. A receipt records the reviewed cohort and summary; it grants no approval. Before training, the gate recomputes the receipt checks and streams the current archives against the expected MD5 and finalized inventory SHA-256. Keep approved artifacts immutable.

The existing receipt is reusable for its bound cohort. The command above is for a missing receipt only. The study uses `acquisition_root` and the relocation receipt to resolve the NVMe inputs.

## Queue authorization

The bounded pilot entry point requires explicit researcher approval and `--authorize-pilots` for execution. `--dry-run-plan` is read-only. The Q8 proposal and approval package are drafts. Final numeric budgets, loss thresholds, recipes, resource reports, stage approvals and launch permission require separate researcher sign-off.

Use `scripts/train_queue.py --preflight` with `--data`, `--receipt`, `--bucket-bank`, `--noise-atlas`, `--class-split`, `--class-mapping`, `--cache-dir`, `--annotation-policy`, `--recipes-map`, `--resource-reports-map`, `--approval-map` and `--budget-approval`. The two architecture maps resolve paths relative to their JSON files. Production requires a clean commit, verified SigLIP 2 assets and a budget binding the exact inputs with `approved`, `q8_production_budget_finalized` and `launch_authorized` all true.

## Stage approval
The training and scoring commands compare the clean checkout's exact commit with the approved stage evidence. During Phase 1, hourly reporting uses a temporary index for GitHub main while the local approval-bound checkout stays pinned. The [reporting workflow](AGENT_WORKFLOW.md#hourly-reports-during-approval-bound-execution) explains the separation. The monitor grants no training or evaluation permissions.



The researcher approves the complete resolved recipe and budget, class split, matched cohort, repeated-source policy and initialization. Obtain the SHA-256 of the approved JSON through the researcher's trusted channel. The hash compares bytes and cannot authenticate a name written inside the file. Use the exact fields below and values from the selected stage. JSON formatting does not affect the canonical recipe digest printed by `validate-config`.

| JSON field | Value |
| --- | --- |
| `schema` | `1` |
| `model` | Model ID from `validate-config` |
| `stage` | Stage identifier from the table below |
| `initialization` | Value from the table below |
| `repository_commit` | Full Git SHA of the clean approved checkout |
| `recipe_sha256` | Canonical JSON digest from `validate-config` |
| `dataset` | Exact `dataset` object in the validation receipt |
| `dataset_receipt_sha256` | SHA-256 of the receipt file bytes |
| `sampling` | The approved `matched_instance_exposures` policy |

| Architecture | Stage | Initialization |
| --- | --- | --- |
| DINOv3 | `ssl` | `scratch` |
| DINOv3 | `gram` | `completed_ssl` |
| DINOv3 | `linear:ssl` or `linear:gram` | `frozen_ema_teacher:ssl` or `frozen_ema_teacher:gram` |
| ConvNeXt V2 | `pretrain` | `scratch` (FG-FCMAE only: `foreground_weighted`, `background_weight=0.0`, `target_normalization="foreground"`) |
| ConvNeXt V2 | `finetune` | `completed_fcmae` |
| ResNet-50 | `train:RESNET-E1`..`train:RESNET-E5` (adaptive progressive SGD sole active recipe) | `scratch` |
| SigLIP 2 | `train` | Object with `checkpoint`, `revision` and `weights_sha256` from the fixed checkpoint record |

Pass `--authorize-training` and splat the stage's evidence arguments into the matching training or resume command. Resume requires the same approved recipe, cohort, code and initialization and a stage-local approval record. Child stages also check their own parent checkpoint identity. Existing legacy checkpoints can still use their original evaluation configuration, while resuming requires evidence recorded at launch. For ResNet-50 (`configs/resnet50_adaptive.json`, `osr-resnet50-adaptive-v1` — the sole active ResNet-50 recipe as of `2026-12-23`), `recipe_sha256` binds `batch_schedule` and `scale_lr: false`; the frozen bucket bank must carry the identical `selection.batch_schedule` (verified via `batch_schedule_sha256` and `training_budget_version`), and the noise atlas manifest must bind the resulting bucket-bank SHA-256. Stale fixed-batch banks, atlases, approvals, or `osr-resnet50-v1` checkpoints are rejected automatically.

## Single-seed policy & readiness gate (2026-12-23)

All initial production runs use master seed `42` and **`1` initial repeat** (`repeat = 1`). Reserved repeat labels `43` and `44` (`repeat = 2, 3`) remain supported via canonical SHA-256 seed derivation v1 (`src/standard_vit/repro.py::repeat_policy`) and require explicit separate authorization (never auto-launched). For ResNet-50 (`RESNET-E1`–`RESNET-E5`, `5` runs × `90` epochs = `450` model-epochs), run `scripts/check_resnet50_readiness.py` with an approval map JSON keyed by profile (`{profile: {"path": ..., "sha256": ...}}`) before invoking `scripts/run_study.py --architecture resnet50 --execute` (see [`docs/RESNET50_VALIDATION_AND_LAUNCH.md`](RESNET50_VALIDATION_AND_LAUNCH.md)). The readiness gate fails closed unless software, production data, approved class split, cohort receipt, frozen bucket bank, verified noise atlas, approved hardware resource validation, and all five stage-specific approvals pass.

~~~powershell
$stageEvidence = @('--receipt', 'C:/OSR-Training/v1.3-c0/dataset-receipt.json',
    '--approval', 'C:/OSR-Training/study/approved-stage.json', '--approval-sha256', '<researcher-provided SHA-256>')
~~~
