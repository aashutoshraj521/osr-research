# Change log
- 2026-12-30 — Added the SSB-inspired Overall, Easy and Hard evaluation, class-level taxonomic diagnostics, paired source bootstrap intervals and hash-indexed report exports. Reused classifier features and scores across the six architectures. Corrected calibration and score unpacking in BUG-056 through BUG-058. Prepared the [SigLIP 2 E1 CPU pilot plan](SIGLIP2_E1_CPU_PILOT.md). The 19 targeted CPU checks passed.
- 2026-12-30 — Extended the existing hourly monitor to cover all 30 experiments, publish aggregate progress to GitHub main and retain the approved training checkout. Added local push recovery, logon monitoring and report verification. The first verified update covered all 30 entries at 15:41:55 IST.



- 2026-12-29 — Restricted research operations to C: on main, removed the legacy scheduled tasks, required a fresh construction destination and isolated historical source paths. Eighteen targeted tests passed. The final approval package binds the 30-run queue and 55 stages to the pushed cleanup commit with launch disabled.

- 2026-12-29 — Recorded researcher authorization to finalize the verified NVMe calibration report, all 6 architecture resource reports, all 55 stage-specific approval bindings (honestly marking `cryptographic_signature: null`, no fabricated signatures), and the Q8 approval package (`approved=true`, `q8_production_budget_finalized=true`, **`launch_authorized=false`**) bound directly to this clean `main` commit. Preserved queue order (`siglip2 → resnet50 → vit → hiera → convnextv2 → dinov3`), seed `42`, `11` detectors, `48 GiB` OSR memory allowance, and storage plan. Zero production training started.

- 2026-12-29 — Finalized DINOv3 SSL/Gram (`16×2`, base LR `0.002`, effective peak `0.0003535533905932738`) across recipes and Q8 approval package, verified pinned `umap-learn==0.5.12` (`requirements-osr.txt`, `pip check` clean, deterministic smoke `max_diff=0.0`), audited full-cohort `float64` evaluation RAM (provisional `configs/osr.json` `memory_mib: 49152`), audited NVMe storage (`324.31 GiB` projected peak vs `412.12 GiB` free), passed `23/23` affected tests, and ran strict clean-checkout 30-run preflight. `launch_authorized=false`.

- 2026-12-29 — Recovered the Q8 queue by its SHA-256 and protected bound queue and approval files from accidental diagnostic overwrites. Seven launch-integration tests passed.

- 2026-12-29 — Verified the 30-run package with the live NVMe receipt and 11-detector registry. The diagnostic confirmed all 55 stage bindings and six resource reports. Launch authorization remains false.

- 2026-12-29 — Completed the 20 corrected DINOv3 arms in 1.4026 GPU-hours. Verified the per-view SSL parents and all applied rates, updated the Q8 draft and recorded the unresolved LR and batch review. Production launch remains disabled.

- 2026-12-29 — Resolved `BUG-051` (`SiglipVisionModel.vision_model` rectangular forward), enabled configured `S11` kNN sensitivity calibration/evaluation independently on `known_validation`, reused exact chunked top-k search in semantic retrieval, hardened standalone `fit-ovr`/`evaluate-ovr` CLI with full provenance/cohort/split verification, wired `--overlay-dir` and `--osr-calibration` across all six runners, extended `scripts/semantic_analysis.py` for multi-shard test combination, and connected secondary OvR, semantic analysis, attribution diagnostics, and 6-comparison paired reports (`E3_vs_E4` priority) into `scripts/evaluate_study.py::execute_lifecycle()`. Verified `38/38` CPU tests PASS (`test_osr_comprehensive` `9/9`, `test_e1_e5_adapters` `7/7`, `test_pretraining_integration` `7/7` 58-step mocked lifecycle + reuse, `test_standard_vit` `15/15`). Post-pilot `umap-learn` pin/install and queue/approval regeneration await active DINOv3 pilot exit.

- 2026-12-29 — Extended shared OSR evaluation from 8 to 11 primary detectors (`S09` MSP, `S10` OpenMax with documented SciPy Weibull MLE, `S11` exhaustive chunked cosine/L2 kNN with SHA-256 source exclusion → `660` primary detector evaluation combinations across `30` runs × `2` views), added separate secondary frozen-feature OvR evaluator (`src/osr/ovr.py`), comprehensive semantic representation analysis (`src/standard_vit/representation.py`: Hit/Precision/macro/kNN vote, geometry/silhouette, effective rank/diversity, adjacent-unknown separability, PCA + graceful UMAP), 11-probe OSR/per-class stability & area-adjusted attribution diagnostics, and 6-comparison scalar paired summary (`E3_vs_E4` priority). Verified `34/34` CPU tests PASS (`test_osr_comprehensive` `7/7`, `test_pretraining_integration` `7/7`, `test_revision_readiness` `5/5`, `test_standard_vit` `15/15`). Logged pre-existing `BUG-051` (`src/models/siglip2.py:52`). Active DINOv3 pilot left undisturbed; zero production training launched.

- 2026-12-29 — Recorded the nine accepted configurations in implementation record 2.8 and added corrected evidence, rate and lineage verification to the Q8 builder. Expanded preflight to check 55 stage bindings and six resource reports. The 24 focused tests passed.

- 2026-12-29 — Recorded corrected DINOv3 pilot authorization, reconciled the 24-hour allowance and added matched masks, per-view parent verification and isolated accounting. Eight focused tests and the dry plan passed.

- 2026-12-29 — Implemented Q8 patience-only stopping and continuation schedules across 11 stages, corrected DINOv3 pilot LR scaling, bound the resolved checkpoint policies and queue order, and refreshed the unapproved 30-run package. The no-training preflight found zero non-approval blockers. Pilot and production authorization remain off.

- 2026-12-28 — Completed all 11/11 bounded Q8 optimization pilots (`7.7603 / 24.00 GPU h`, fixing 1-line `convnextv2` `transfer_encoder` call in `scripts/run_bounded_pilots.py`), built the consolidated unapproved approval package (`C:/OSR-Training/study/approval_package/`, right-sized `1,883.82 h` max / `1,376.20 h` expected vs `5,684.65 h` naive, SigLIP 2 NVMe cache `308db300...`), and verified the genuine 30-run no-training preflight (`0` non-approval blockers; all `94` blockers are solely researcher-controlled approvals). Documented `BUG-032` DINOv3 double-scaling caveat and stopped cleanly at the final approval gate.

- 2026-12-28 — Updated the Q8 draft builder to distinguish pilot evidence, NVMe measurements and fallback estimates. Verified the study cache, six recipes and all approval flags. Three regression tests passed.

- 2026-12-28 — Consolidated the Windows runtime on `main`, updated both disabled supervisor actions, verified the existing NVMe receipt and restored the synthetic parity fixture. Added explicit pilot and queue authorization checks. The 112 focused tests and registry validation passed.

- 2026-12-28 — Integrated finalized `Q1`–`Q13`/`Q8` stack onto `main` after Codex `5424b79`, resolved `BUG-018`/`BUG-024`/`BUG-025`/`BUG-026`, built & verified NVMe `relocation_receipt.json` (`c254bb48...`), `cohort.csv` (`88db0e3f...`), `dataset.json` (`5f27b884...`), `K=8` `known_train` bucket bank (`51d03205...`), pixel-verified `E5` noise atlas (`415571e1...`), final NVMe 11-stage × 4-bucket + `0..16`-worker calibration (`1d60223f...`, `0` OOMs/overflows/WDDM paging, `nw=4` `4,431.3 img/s` steady, DINOv3 KoLeo `b=16 vs 4` `+56.9%` SSL / `+87.0%` Gram), Q8 NVMe budget proposal (`3349880c...`, `153.19 h` naive pilots, `5,684.65 h` max upper bound), and launch-gated `sequential_30run_queue.json` (`7d562cda...`). Verified `46/46` focused tests, `run_study.py --validate`, `optimization_policy.py validate-recipes`, and fail-closed `--launch`. The receipt and final Q8, recipe and launch approvals were pending at that checkpoint.

- 2026-12-28 — Verified the stable NVMe copy of `run_prod_c992530a1e9c` at 15:11:29 IST. All 2,413,786 copied files matched, including the full construction snapshot and five acquisition archive hashes. Two live supervisor files and activation remain pending.

- 2026-12-28 — Recorded the approved class split, duplicate policy, foreground checkpoint selection and Q8 strategy. Implemented the 11-stage checkpoint and calibration framework. See [research decisions](RESEARCH_DECISIONS.md) and [calibration](BATCH_SIZE_CALIBRATION.md).

- 2026-12-28 — Completed metadata-only `SOURCE_DUPLICATE_CANDIDATE` near-duplicate investigation (`source_pairs.csv`, `7.691s`, `HDD` `0%`, Codex PIDs `58288`/`28384`/`42556` undisturbed) and archived the tested `BUG-024` patch/tests/evidence to Git-ignored `.cache/pending-patches/bug024/` (`SHA256SUMS.json`): published [`docs/NEAR_DUPLICATE_ASSESSMENT.md`](NEAR_DUPLICATE_ASSESSMENT.md) (`0` exact survivors post-`BUG-024`; `37,728` unconfirmed `dHash ≤ 4` pairs showing `1,912`-source false-positive chaining vs `35` cross-boundary `d=0` pairs / `51` sources / `0` `eval↔eval`; no policy or sample exclusions changed).

- 2026-12-28 — Recorded researcher-approved `BUG-024` / [`RD-022`](RESEARCH_DECISIONS.md) conservative cohort-layer exclusion policy (`exclude_all_conflicting_wnid_exact_sha256_v1`), prepared and verified isolated scratch patch (`git apply --check` exit `0`, `6/6` unit tests OK incl. `RevisionReadinessTests`, awaiting safe `main` integration post-Codex PIDs `58288`/`28384`/`42556`), and computed provisional real-data post-exclusion statistics (`8.759s`, `HDD` `0%`): `1,421` groups / `2,855` sources / `3,143` instances excluded (`523` classes), `0` remaining exact SHA-256 duplicates, `413,896` sources / `492,358` instances retained (`100%` class coverage, pre-XML check).

- 2026-12-28 — Completed lightweight preliminary matched-cohort assessment for unapproved RD-016 candidate `cand_700k_100uv_200u` on verified `v1.3-c0` (`63.657s` single column-selective pass, `HDD` disk time `0.00%–0.05%`, Codex PIDs `58288`/`28384`/`42556` undisturbed): published [`docs/PRELIMINARY_COHORT_ASSESSMENT.md`](PRELIMINARY_COHORT_ASSESSMENT.md) (`100%` class coverage, active counts, exclusion breakdown, downstream `prepare_cohort.py` → `validate_training_data.py` → `known_train`-only `analyze_resnet50_buckets.py freeze` → `atlases`/`verify-atlas` commands) and logged [`BUG-024`](BUG_TRACKER.md) (`1,421` active within-split exact `source_image_sha256` `diff_wnid` duplicate groups — `1,392` `train`, `29` `validation` incl. `19` cross-partition — blocking `prepare_cohort.py` and `paired_samples()`).



- 2026-12-28 — Started the restartable NVMe copy for `run_prod_c992530a1e9c` at 07:36:23 IST. The two live download supervisor files are deferred.

- 2026-12-27 — Completed C0 + D_adapt production for `run_prod_c992530a1e9c`. The three receipts agree. Full verification passed for 672,574 nonempty foreground images with zero integrity errors. Published [aggregate results](PROJECT_STATUS.md#c0--d_adapt-production-complete-and-verified-2026-12-27) for 671,622 active instances, including split counts, duplicate dispositions, storage, runtime and geometry.

- 2026-12-27 — Independent full-pixel verification passed for `run_prod_c992530a1e9c`. The geometry summary is available and the supervisor is checking the construction snapshot before issuing the final receipt.

- 2026-12-26 — The supervisor accepted the production construction snapshot and started independent full-pixel verification for `run_prod_c992530a1e9c`.

- 2026-12-26 — Confirmed the C0 + D_adapt construction receipt and matching provenance for `run_prod_c992530a1e9c`. The supervisor is checking file hashes before independent verification.

- 2026-12-26 — Confirmed SQLite compaction with all 672,578 instance rows retained. The builder is preparing the construction receipt before independent verification.

- 2026-12-26 — The C0 + D_adapt builder passed its internal construction audit and began SQLite checkpoint compaction. Independent full verification and descriptive geometry remain pending.

- 2026-12-25 — Confirmed the production Parquet row counts for 573,036 sources, 672,578 boxes and 672,578 foreground records. The builder is checking saved records against SQLite before issuing the construction receipt.

- 2026-12-25 — Confirmed foreground inference and duplicate review for all 672,578 eligible boxes across 573,036 sources, with zero recorded errors. The construction audit is active. Full post-build verification and descriptive geometry remain pending.

- 2026-12-24 — Confirmed the three-quarter C0 + D_adapt extraction milestone with 514,927 committed instance records (76.56%) and zero recorded errors. Full verification and geometry analysis remain pending.

- 2026-12-24 — Verified that C0 + D_adapt production extraction passed halfway (345,983 committed instance records, 51.44%, zero errors). The recovered writer remains healthy, with final verification and geometry pending.

- 2026-12-23 — Verified completion of the host-suspension recovery. All 187,946 prior instance records were reused, duplicate-pair totals matched the original index, and fresh extraction advanced to 202,235 committed records (30.07%) with zero errors. BUG-019 remains open for a future watchdog repair.

- 2026-12-23 — Recorded measured Windows hardware and the physical batch calibration plan (RD-021); all eleven stages remain pending verified dataset construction, NVMe relocation and GPU availability. Existing recipes, 30 primary runs and production extraction preserved.

- 2026-12-23 — Completed final pre-training integration corrections directly on `main` under the new **main-only development policy** (`IMPLEMENTATION_RECORD.md` v2.2, `RD-019`, `BUG-018` software contract): completed full 10-step automatic OSR evaluation lifecycle in `scripts/evaluate_study.py` (`schema: 2`, `osr_common_evaluation_v3`, `--execute-all`, verified `.provenance.json` + SHA-256 reuse, strict oracle exclusion), enforced unconditional common `--bucket-bank` across `E1`–`E5` and fixed `vit`/`hiera` directory `--output` resolution, generalized `src/osr/artifacts.py` + `src/standard_vit/features.py` (`reference_condition` override) for canonical `E1`–`E5`/`RESNET-E1..E5` dynamic exports, strengthened `scripts/run_study.py` fail-closed preflight/approval/recipe binding (`schema: 2` `final-model-registry.json`, `load_registered_recipe()`), and implemented verified NVMe relocation-evidence software contract (`src/experiments/relocation.py`, `scripts/verify_relocation.py`, `src/standard_vit/study.py::load_cohort()`) without moving any files. Fixed `scripts/run_study.py:1074` (`getattr(args, "config", None)`) caught during regression. Verified `87/87` unique executed CPU tests PASS (`0` failures/errors/skips) plus CLI checks; live `C0 + D_adapt` extraction and actual NVMe migration undisturbed; zero production training launched.

- 2026-12-23 — Completed all `15` previously pending non-ResNet `E2`/`E3`/`E5` runtime preprocessing adapters, `state_dict`-preserving rectangular support across ViT-B/16, Hiera-Base sparse MAE, DINOv3 axial RoPE, ConvNeXt V2 FG-FCMAE, and SigLIP 2, unified 6-architecture execution handlers in `scripts/run_study.py`, and the 60-cell common evaluation orchestrator `scripts/evaluate_study.py` (`IMPLEMENTATION_RECORD.md` v2.1, `RD-018`, `BUG-009` note, `configs/experiment_registry.json` `pending_e1_e5_adapter_experiments: []`). Fixed architecture-scoped `paired_run_prefix` so `E1`–`E5` share identical `derived_global_seed` and initialization groups; protected `E5` against eval-label leakage, candidate-augmentation bleed, and calibration reuse; enforced fail-closed preflight and checkpoint post-verification. Verified `120/120` unique executed CPU tests PASS (`tests/test_e1_e5_adapters.py` `7/7` + `113` existing; `1` external-fixture skip; `0` failures/errors); GPU verification and post-dataset approvals remain pending. Live `C0 + D_adapt` extraction and NVMe migration (`BUG-018`) undisturbed; zero production training launched.

- 2026-12-23 — Finalized exactly six recognition architectures, one active training pipeline each, five preprocessing conditions (`E1`–`E5`) per architecture, `master_seed: 42`, `initial_repeats: 1`, and `30` canonical primary runs (`IMPLEMENTATION_RECORD.md` v2.0, `RD-017`, `configs/experiment_registry.json`, `src/experiments/study_registry.py`, `scripts/run_study.py`). Removed 12 superseded files (`configs/{hiera,resnet50,standard_vit,standard_vit_recipe.template}.json`, `configs/recipes/{hiera_supervised_pilot,standard_vit_pilot}.json`, `scripts/{hiera,run_resnet50_study,standard_vit}.py`, `src/standard_vit/{cli,smoke,summary}.py`), `dinov3_vits16`, ConvNeXt V2 `standard_fcmae`/`--supervised-only`, ViT pretrained fallback, and fixed-batch primary ResNet-50 execution paths while retaining shared infrastructure (`src/standard_vit/`, `src/models/hiera.py`, `src/resnet50/schedule.py`, `src/osr/`). Updated `configs/optimization_policies.json` (`10` stage entries) and all model runbooks; confirmed DINOv3 scratch agreement between §09 and code; documented `15` pending non-ResNet `E2`/`E3`/`E5` runtime adapters (`BUG-009`, fail closed). Verified `113/113` executed CPU tests PASS (`1` external-fixture skip, `0` failures/errors) and all CLI validations PASS. Zero extraction files modified; live `C0 + D_adapt` extraction and NVMe migration (`BUG-018`) undisturbed; zero production training launched.

- 2026-12-23 — Completed repository integration, universal single-seed policy, and ResNet-50 training-readiness infrastructure (`IMPLEMENTATION_RECORD.md` v1.15, `RD-015`, `RD-016`): merged `origin/feat/integrate-supcon-hiera-opt-policy` (`b006518`) into `main` (`239eb6f`) preserving `dba5746` and newer `main` commits; set active configs to `master_seed: 42`, `1` initial repeat, and reserved additional repeat seeds `43`/`44` (keeping legacy `configs/resnet50.json` untouched at `repeats: 3`); added picklable `WorkerInit` DataLoader seeding across trainers; added WordNet DAG class-partition framework (`src/experiments/partition.py`, `scripts/prepare_class_partition.py`, `docs/CLASS_PARTITION_RECOMMENDATION.md` — proposed, unapproved, DAG-safe Wu-Palmer), matched cohort builder (`src/experiments/cohort.py`, `scripts/prepare_cohort.py`), bucket/atlas verification helpers, fail-closed readiness gate (`scripts/check_resnet50_readiness.py`), sequential 5-run ResNet-50 training orchestrator (`scripts/run_resnet50_study.py`, `450` model-epochs), 10-cell common evaluation/8-detector orchestrator (`scripts/evaluate_resnet50_study.py`), and launch runbook (`docs/RESNET50_VALIDATION_AND_LAUNCH.md`). Verified `89/89` focused CPU tests PASS (`0` skips) and read-only CLI checks PASS. Live `C0 + D_adapt` extraction and NVMe migration (`BUG-018`) left completely untouched.

- 2026-12-23 — Documented host sleep and automatic same-run cooperative recovery (BUG-019). The checkpoint retains 187,946 instance records (27.94%) and zero error rows. Replacement builder startup verification is active.

- 2026-12-22 — Production foreground processing passed one-quarter completion (182,812 committed instance records, 27.18%, zero errors). The original supervised run continues; final dispositions and verification remain pending.

- 2026-12-22 — Integrated `feat/vit-supcon` (`dd77d7e`) and `feat/hiera-mae` (`20d7601`) into isolated worktree branch `feat/integrate-supcon-hiera-opt-policy` based on `origin/main` (`e3ae0f8`), preserving live `C0 + D_adapt` extraction, ResNet-50 adaptive batch-size scheduling (`RD-011`, `configs/resnet50_adaptive.json`, `src/resnet50/schedule.py`), storage migration audit (`SSD_MIGRATION_AUDIT.md`, `BUG-018`), `HIERA-MAE` (`RD-012`), and `VIT-SUPCON` (renumbered to `RD-013`, noting original branch `RD-011`). Added shared optimization policy infrastructure (`src/optimization/{__init__,policy,recipes,pilot}.py`), canonical registry (`configs/optimization_policies.json`), five schema-valid pilot templates (`configs/recipes/*_pilot.json`, keeping fail-closed null templates intact), CLI (`scripts/optimization_policy.py`), and `tests/test_optimization_policy.py`; wired opt-in hooks in `src/{standard_vit,vit_supcon,hiera_mae}/engine.py`, `src/convnextv2/trainer.py`, and read-only `reference_lr_scaling_info()` in `src/dinov3/trainer.py` without activating progressive batching on DINOv3 SSL/Gram or SigLIP 2 or altering authorized ResNet-50 behavior. Passed `85/85` focused CPU tests (`84.280s`, `CUDA_VISIBLE_DEVICES=""`) plus all 6 recipe CLI checks and `test_optimization_policy` `7/7` re-run (`0.050s`). Recorded `RD-014` and updated `IMPLEMENTATION_RECORD.md` (`v1.14`, `§17`), `EXPERIMENT_PLAN.md` (`§8`), `PROJECT_STATUS.md`, `RESEARCH_DECISIONS.md`, and architecture runbooks. No GPU profiling, synthetic training, or production training executed.

- 2026-12-22 — Audited the live C0 extraction's SSD/HDD storage configuration and independent performance window. Recommended completing extraction and verification on HDD before verified, resumable staging of both training datasets on C:. Recorded capacity, throughput, projected timing, the canonical path-provenance constraint (BUG-018), and the follow-on migration procedure in [SSD storage audit](storage/SSD_MIGRATION_AUDIT.md).

- 2026-12-22 — Implemented and software-verified researcher-approved progressive effective batch-size scheduling (`adaptive_progressive_cosine_v1`, `configs/resnet50_adaptive.json`, `osr-resnet50-adaptive-v1`, `scale_lr: false`) with cosine-calibrated linear LR scaling (`linear_noise_scale_v1`), momentum preservation, physical-micro-batch BatchNorm, revised variable update-budget accounting, extended training telemetry, epoch-boundary resume across transitions, and bucket-bank/atlas/approval binding (`21/21` focused unit tests PASS; `31.1044%` theoretical optimizer-update reduction at historical `N=592,214`, not guaranteed wall-clock speedup; empirical ImageNet/OSR benefits unverified). Preserved fixed-batch recipe (`configs/resnet50.json`, `osr-resnet50-v1`), ResNet-50 V1.5 architecture, other models, and live C0 production extraction untouched. Added `RD-011` and updated authoritative documentation.

- 2026-12-22 — Confirmed all 80,364 eligible validation instance records across 49,921 sources are committed, with 7,980 additional training records already processed. Production extraction remains active with zero recorded errors; final disposition and full-dataset verification are pending.

- 2026-12-22 — Confirmed original-image ingestion (1,331,167 committed source rows), completed duplicate indexing (39,536 candidate pairs) and the start of C0 + D_adapt foreground extraction (4,515 committed instance rows, zero error rows). The same supervised production writer remains healthy; final dispositions and strengthened full verification are pending.

- 2026-12-21 — Recorded the final logged ingestion checkpoint (1,331,000 of 1,331,167 enumerated sources), ongoing duplicate-index database growth and sustained SQLite read contention (BUG-005 follow-up). Same production writer and supervisor remain active, with exact final ingestion and duplicate totals pending a readable committed snapshot.

- 2026-12-21 — Confirmed same-run staging recovery and initial original-image ingestion: both XML archives fully staged (594,546 XMLs), actual full inventory 1,331,167 images and 66,000 persisted source rows; no new stalls/retries. Logged BUG-017 (XML-count-based ingestion display denominator) and verified BUG-016 mitigation through staging. Production writer preserved; extraction and final verification pending.

- 2026-12-21 — Implemented approved ViT-B/16 two-stage Supervised Contrastive Learning (`VIT-SUPCON-ORIGINAL`, `VIT-SUPCON-FOREGROUND`, Khosla et al. NeurIPS 2020) in an isolated Git worktree on branch `feat/vit-supcon` while `C0 + D_adapt` production dataset construction runs undisturbed on `main`: added `src/vit_supcon/{__init__,config,model,loss,data,diagnostics,engine,study,cli}.py`, `scripts/vit_supcon.py`, `configs/vit_supcon.json`, `configs/vit_supcon_recipe.template.json`, `tests/test_vit_supcon.py`, and `docs/models/VIT_SUPCON.md`; updated `docs/IMPLEMENTATION_RECORD.md` (§12.1), `docs/EXPERIMENT_PLAN.md`, `docs/RESEARCH_DECISIONS.md` (`RD-013`, originally drafted as branch `RD-011` prior to integration with `origin/main` `dba5746`), `docs/PROJECT_STATUS.md`, and `docs/CHANGELOG.md`. Focused CPU tests passed (`test_vit_supcon.py` 15/15 in `9.639s`, `test_standard_vit.py` 19/19 in `7.883s`, `test_hiera.py` 7/7 in `5.325s`, `CUDA_VISIBLE_DEVICES=""`). No production training, GPU benchmarking, or dataset-construction changes performed.

- 2026-12-21 — Implemented approved Hiera-Base two-stage sparse Masked Autoencoder (MAE) pretraining + end-to-end fine-tuning (`HIERA-MAE-ORIGINAL`, `HIERA-MAE-FOREGROUND`, aligned with `facebookresearch/hiera` `b12b842542ee5c757fcfec8c41f6b56fcbe89b65`, adapted to `q_pool=3` for exact 1:1 `timm==1.0.31` transfer and padding-aware FP32 reconstruction) in isolated worktree `feat/hiera-mae` while `C0 + D_adapt` production runs undisturbed on `main` and ViT-SupCon remains untouched on `feat/vit-supcon`: added `src/hiera_mae/{__init__,config,masking,model,data,engine,study,cli}.py`, `scripts/hiera_mae.py`, `configs/hiera_mae.json`, `configs/hiera_mae_recipe.template.json`, `tests/test_hiera_mae.py`, and `docs/models/HIERA_MAE.md`; updated `docs/IMPLEMENTATION_RECORD.md` (`v1.14`, §16), `docs/EXPERIMENT_PLAN.md`, `docs/RESEARCH_DECISIONS.md` (`RD-012`), `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md`, and `docs/models/HIERA.md`. Focused CPU tests passed (`test_hiera_mae.py` 10/10 in `10.222s`, `test_hiera.py` 7/7 in `5.155s`, `test_standard_vit.py` 19/19 in `8.389s`, `CUDA_VISIBLE_DEVICES=""`). No production training, GPU benchmarking, or dataset-construction changes performed.

- 2026-12-21 — Recorded production staging recovery: the default 30-minute watchdog falsely classified pre-Inventory staging as a stall (BUG-016). Verified current same-run supervisor is already operating with a six-hour stall threshold, 124,559 staged train XML files preserved, SQLite signature unchanged, writer active; full source ingestion and final verification pending. No live process or code changes by this inspection.

- 2026-12-21 — Verified actual durable progress for production run `run_prod_c992530a1e9c`: successful startup archive checks, persisted expected SQLite signature (32,768 B), and train annotation staging growth from 4,492 to 7,441 committed XMLs. Supervisor remains active in original-image ingestion; source and foreground counts still zero during staging.

- 2026-12-21 — Launched approved C0 production run `run_prod_c992530a1e9c` under the independent Windows `OSR-ImageNet-Build-v13-C0-Supervisor`. Scheduled task, live writer and held writer lock verified; startup archive hash I/O observed. Persistent supervisor and local completion follow-up remain active; production counts and final verification pending.

- 2026-12-21 — Refreshed the invalidated C0 proofs against repaired source `e1e8dcc`: five-source/seven-instance smoke, 7/7 regression, strengthened full-pixel verification and supervisor readiness `run_prod_c992530a1e9c` all passed. Original QC approval receipt and measured resource projection verified; all authorized launch preconditions satisfied.

- 2026-12-21 — Implemented and verified authorized BUG-010–015 pre-extraction repairs: exact annotation/source/methodology and C0 metadata checks, valid-empty accounting, raw-geometry validation and durable run-bound completion/recovery receipts. Targeted 59-test suite and three final affected checks passed. Existing 84-instance manual QC explicitly approved and production launch conditionally authorized, with invalidated readiness proof refresh pending.

- 2026-12-21 — Completed the focused pre-extraction review at `243acfa`: reused prior C0 verification, confirmed six previously unregistered defects in independent final verification, recovery completion and XML geometry validation (`BUG-010`–`BUG-015`), updated unresolved issue dispositions and retained the production hold. Created [`RESEARCH_DECISIONS.md`](RESEARCH_DECISIONS.md) (RD-001–010), documented approved decisions and the open OSR hypothesis, and made its maintenance permanent in `AGENTS.md` and `AGENT_WORKFLOW.md`. Documentation-only milestone. No extraction or recognition training executed.

- 2026-12-21 — Migrated production foreground extraction to researcher-approved **`C0 + D_adapt`** (`preprocessing_version = "1.3"`, schema `1.3.0`, `native_tight_rect_v1`), removing DINOv2 from active extraction while preserving historical C2 code/weights/artifacts and downstream DINOv3 recognition: updated `src/{vision,instance,build,readiness,reports,storage,capacity}.py`, `src/standard_vit/study.py`, `configs/{METADATA_SCHEMA.json,production.yaml}`, method-aware `scripts/{regression,build_supervisor,verify_constructed_datasets,verify_resnet50_smoke_v13,benchmark_v13,qc_sample_v13,measure_storage,analyze_geometry}.py`, `scripts/install_build_supervisor.ps1`, and unit tests; passed real-data C0 Steps 1–9 (`osr_c0_v13.yaml`, `smoke-v1.3-c0` `run_smoke_140bdb312243`, `7/7` C0 regression in `docs/storage/regression_v13_c0.json`, **`64.28` projected GPU hours** `<= 125.0h` `gate_passed: true` with `588.72 GiB` remaining free reserve `>= 100 GiB`, `84`-instance C0 QC sample with `9` contact sheets and `manual_review_performed: false`, and `build_supervisor.py verify` pass + C2 rejection); created centralized [`docs/BUG_TRACKER.md`](BUG_TRACKER.md), enforced permanent bug-tracking policy in `AGENTS.md` and `docs/AGENT_WORKFLOW.md`, and updated `docs/{IMPLEMENTATION_RECORD,DATASET_CARD,BUILD_SUPERVISOR,PROJECT_STATUS,CHANGELOG}.md` and `README.md`.

- 2026-12-21 — Published the [foreground component filtering efficiency review](FOREGROUND_FILTERING_REVIEW.md) from historical evidence revision `b81bb69d6576aa0dab419d838a53258abc260dcb`. The isolated five-candidate comparison recommends P1 for researcher review (64.40 projected construction hours, 4.92× versus the prior 316.78-hour reference, comparable measured segmentation). All five native subset audits passed. Production code, frozen scientific record and resource gates are preserved; production remains halted pending approval.


- 2026-12-17 — Completed v1.3 recovery verification and enforced the R3.8 resource-budget halt: verified R1 `bind_export` evaluation feature-contract parity (`src/convnextv2/cli.py`, `src/siglip2/cli.py`) and `1.2.0`/`1.3.0` schema compatibility; verified R2 persistent Task Scheduler build supervisor (`scripts/build_supervisor.py`, `scripts/install_build_supervisor.ps1`, `docs/BUILD_SUPERVISOR.md`, `tests/test_build_supervisor.py`, PowerShell AST `0` errors); added read-only `smoke-v1.2` unpadded RGB/mask & `DynamicDataset` `E4`/`foreground` tensor parity to `scripts/verify_resnet50_smoke_v13.py` and fixed `sys.path` shadowing (`src/` before `scripts/`) in `tests/test_{build,download}_supervisor.py`, passing `202/202` `unittest discover -s tests -v` (`321.271s`, `0` failures/errors/skips); passed R3 Steps 1–7 (`run_smoke_0e741ed4226c`, `7/7` v1.2 regression parity with `3.71%` byte savings / `44.3%` square-padding pixel savings / `50.89%` vs `v1.1`, `verify_constructed_datasets.py`, `verify_resnet50_smoke_v13.py` `56` matched cases, and `84`-instance `qc_sample_v13.py` across 17 strata / `9` contact sheets / `mean_pred_iou 0.9159`); halted production launch at R3 Step 8 (`scripts/benchmark_v13.py`: `128` sources / `147` boxes projected `284.23` GPU hours > `125.0` launch gate, `gate_passed: false`, while `631.93 GB` disk reserve >= `100 GiB` passed); updated `docs/{IMPLEMENTATION_RECORD,DATASET_CARD,RECOVERY_AUDIT,PROJECT_STATUS,CHANGELOG}.md`.

- 2026-12-17 — Integrated the five versioned ResNet-50 conditions, native and legacy reading, matched augmentation, centered atlases, and bucket batching that preserves sample exposures. Verified real smoke parity and repaired the ResNet-50 semantic feature contract.

- 2026-12-17 — Recorded the approved native foreground reader contract and five-condition ResNet-50 study.

- 2026-12-17 — Prepared Phase 3 post-acquisition pipeline under isolated config `osr_v12.yaml` (preserving `osr.yaml`, `osr_phase1.yaml`, and `acquisition/smoke*` baselines): passed `--smoke` (`run_smoke_0f6ea8ecd812`, `7` instances, `39.78s`), `regression.py` (`7/7` matched, `48.99%` savings), `check_ablation.py`, `--estimate-storage` (`135.97 GB` steady / `170.82 GB` streaming peak vs `831.70 GB` free), isolated resumability checks, and RTX 4000 Ada throughput projection (`~100–104h` GPU); implemented `src/experiments/` (`__init__`, `noise`, `resampling`, `conditions`, `diagnostics`, `exposure`, `geometry`, `bucketing`, `sampler`, `compatibility`) with WNID-keyed fixed class-specific `E5` noise (`seed_v1`, coordinate-tiled without interpolation, `1,000`-WNID `meta.mat` collision check `0/0` saved at `(224, 224)`), tight-rectangle recovery & 4-variant resampling audit across all 7 smoke instances, strict train/eval leakage separation + 8 inference diagnostics + gated oracle probe, full-dataset exposure comparisons (`523,115` train / `49,921` val sources), `BucketBatchSampler`, and fail-closed §23 post-build verifier (`scripts/verify_constructed_datasets.py`); analyzed real 1,000-class source/XML-box geometry across `523,115`/`592,214` train and `49,921`/`80,364` val items (`analysis/v1.2/`), showing Method C direct bucketing cuts `224x224` padding from `26.84% -> 2.45%` (sources) and `31.79% -> 8.24%` (boxes) at `K=8` while mixing `31.09` classes/batch; audited 6 model architectures read-only; updated `docs/EXPERIMENT_PLAN.md`, `docs/DATASET_CARD.md`, `docs/PROJECT_STATUS.md`, `docs/PHASE3_GEOMETRY_AND_COMPATIBILITY.md`, and `docs/storage/regression.json`. Full `~100–104h` GPU dataset build remains gated on explicit researcher authorization and independent-terminal launch.

- 2026-12-17 — Completed `ILSVRC2012_img_train.tar` acquisition (`147,897,477,120` B, `70,524/70,524` pieces, official MD5 `1d675b47d978889d74fa0da5fadfb00e`, SHA-256 `b08200a27a8e34218a0e58fde36b0fe8f73bc377f4acea2d91602057c3ca45bb`) autonomously under `OSR-ImageNet-Download-Supervisor` after `2026-12-16` Windows logon recovery; completed post-download `download_torrent.py verify`, full `audit_imagenet.py` (`3,365.6s`: `1,000/1,000` train classes, `1,281,167/1,281,167` decoded train images, `50,000/50,000` decoded val images, `523,115` train / `49,921` val policy-eligible sources, `592,214` train / `80,364` val policy-eligible boxes), canonical external config `osr.yaml`, `inventory_inputs.py --config osr.yaml --finalize`, and `readiness.preflight` (`acquisition/inventory/verified.json`, `post_download_completion.json`, `production_approval_generated: false`); updated `docs/DATASET_VERIFICATION_REPORT.md`, `docs/storage/dataset_verification_class_coverage.csv`, `docs/DATASET_CARD.md`, `docs/DOWNLOADS.md`, `docs/DOWNLOAD_SUPERVISOR.md`, and `docs/PROJECT_STATUS.md`.

- 2026-12-15 — Fixed internal shutdown signal (`_shutdown_requested`) leaving `STOP` behind and falsely locking out recovery as `USER_PAUSED`, fixed Windows `PermissionError` race in `test_verifying_phase_is_exempt_from_stall_restart`, fixed `-Action stop` timing/ordering and adopted-writer stop termination, added concurrent-checkpoint re-read in `verify` and external `recheck` mode detection in `status`, and skipped redundant `Start-ScheduledTask` when already `Running` (`28/28` supervisor tests passing on Python 3.12.10; `80/80` combined suite passing in `.venv`; `5/5` stall-exemption stress test passing); observed live 14-minute DNS outage auto-recovery (`13:35:28–13:49:17 IST`), cleanly cycled live `OSR-ImageNet-Download-Supervisor` (`PID 16132` under `svchost.exe` `PID 2864` -> `PID 10824`), and verified `ILSVRC2012_img_train.tar` advancing to `48,991/70,524` verified pieces (`102,741,573,632` B, `69.47%`).

- 2026-12-15 — Fixed live `-Action verify` mid-checkpoint `writer.lock` in-flight byte handling (`<= CHECKPOINT_BYTES + piece_length`), 64-bit `[int64]$i.LastTaskResult` serialization/status display (fixing `{}` on `UInt32` `2147946720`), and immediate `_run_recheck()` cooperative stop on `SUPERVISOR_STOP`/`STOP` (`25/25` supervisor tests passing on bare Python 3.12.10; `77/77` combined suite passing in `.venv`); verified clean stop/resume cycle, active-transfer `-Action verify` (`exit 0`, `10,485,760` B in-flight, `last_task_result: 2147946720`), and real-world DNS/TimeoutError recovery with `OSR-ImageNet-Download-Supervisor` (`PID 48156` under `svchost.exe` `PID 2864` -> `PID 45800`) advancing `ILSVRC2012_img_train.tar` past `48,852/70,524` verified pieces (`102,450,069,504` B, `69.27%`).

- 2026-12-15 — Diagnosed the 2026-12-13 Windows Update interruption (`User32/1074` + `Winlogon/7002`), hardened `scripts/download_torrent.py` (completed `recheck` guard, post-promotion crash recovery, live lock-aware status, `Retry-After` & TLS error diagnostics, signal cleanup, 45s/300s stream timeouts), implemented and review-hardened persistent self-recovering `scripts/download_supervisor.py` + `scripts/install_download_supervisor.ps1` + `docs/DOWNLOAD_SUPERVISOR.md` + `tests/test_download_supervisor.py` (21/21 supervisor tests passing on bare Python 3.12.10; 73/73 combined suite passing in `.venv`), validated end-to-end throwaway Task Scheduler lifecycle (`OSR-Test-Throwaway`), and relaunched `OSR-ImageNet-Download-Supervisor` under `svchost.exe` (`PID 2864`) advancing `ILSVRC2012_img_train.tar` cleanly past `48,669/70,524` verified pieces (`102,066,290,688` B, `69.01%`).

- 2026-12-15 — Verified all validation images and annotations, the devkit, the full training XML archive and 679 readable training class archives. Published per-class coverage and readiness evidence. The remaining 46.71 GB of the training tar blocks production preparation.

- 2026-12-15 — Opened the ImageNet-1K dataset integrity audit and captured the initial stalled training transfer state.

- 2026-12-11 — Documented the approved frozen-classifier S01–S08 protocol and real-feature verification workflow. Production remains gated.

- 2026-12-11 — Added the guarded OSR lifecycle, paired reporting and deferred numerical verification commands.

- 2026-12-11 — Added the frozen-classifier OSR scorer core and six-family feature export adapters. Numerical verification awaits approved real features.

## 2026-12-11 — Six-architecture readiness verification

Recorded the integrated 105-test regression, offline SigLIP 2 check, full-size synthetic DINOv3 restart, verified shared semantics and remaining scientific and dataset gates. Preserved the five-architecture evidence as historical.

## 2026-12-11 — Shared classifier feature and semantic interfaces

Unified feature provenance and semantic analysis across six classifier exports. Extended existing native-mask probes to all six and fixed input attribution through the frozen DINOv3 probe.

## 2026-12-11 — Six-family production approval

Added canonical data and researcher approval checks to every production training stage. Verified the existing SigLIP 2 snapshot offline and added a read-only preprocessing regression mode.

## 2026-12-11 — SigLIP 2 integration and verification

Added the pinned Base/16 recognition model, shared known-class text cache, paired sigmoid fine-tuning, pretrained reference, visual and concept scorers, and native-mask diagnostics. Verified the official weights and one FP16 update, checked exact fixture resumption, and passed the six-family regression suite.

## 2026-12-11 — SigLIP 2 authorization

Recorded the approved two-profile integration, pretrained reference evaluation and dataset-independent verification scope.

## 2026-12-11 — Integrated architecture verification

Passed the committed five-family regression and recorded synthetic restart, CUDA and CPU results, knownness checks, remaining methodology gates and main synchronization.

## 2026-12-11 — Guarded Hiera and five-family integration

Integrated Standard ViT, completed Hiera scratch training and paired verification, and added shared classifier access, DINOv3 feature export, and stricter resume and score validation.

## 2026-12-11 — Foreground-aware ConvNeXt V2 pretraining

Audited the Base encoder and dense masked decoder. Added the paired foreground-weighted objective, packed-mask preflight, coverage reporting, and explicit standard FCMAE checkpoint compatibility.

## 2026-12-10 — Standard ResNet-50 V1.5

Added scratch ResNet-50 with paired original and foreground recipes, shared cohort and bucket loading, resumable SGD, raw pooled and intermediate features, calibrated MLS and energy cross-evaluation, and a Windows runbook.

## 2026-12-10 — ConvNeXt V2-Base and FCMAE

Added the paired scratch FCMAE and supervised fine-tuning stages with dense masked convolutions, strict encoder transfer, rectangular batches, checkpoint recovery, shared MLS evaluation, and reconstruction and feature exports.

## 2026-12-10 — Paired DINOv3 Windows workflow

Added paired native SSL and Gram stages, atomic recovery, the frozen teacher linear probe and shared MLS evaluation. Added synthetic verification and a single-GPU pilot recipe.

## 2026-12-10 — DINOv3 backbone and objectives

Added scratch B/16 and S/16 and single-process DINO, iBOT, KoLeo and Gram objectives.

## 2026-12-10 - Standard Hiera-Base (`hiera_base_224`) Classifier Module & Documentation

Implemented the standard 2D Hiera-Base (`hiera_base_224`) image-classification wrapper in `src/models/__init__.py` and `src/models/hiera.py` using the pinned `timm==1.0.31` library (`pretrained=False`, dynamic positive integer `num_classes`, raw classification logits `[B, K]`, upstream `forward_features` `[B, 49, 768]` + `forward_head(..., pre_logits=True)` pooled features `[B, 768]`, fixed `[B, 3, 224, 224]` input validation, `51,524,968` parameters at `K=1000`, all `requires_grad=True`, and dual `src.models` / `models` import compatibility). Added CPU acceptance tests in `tests/test_hiera.py` (`7/7` tests passing in `6.387s`; full repository suite `61/61` tests passing in `147.378s` with `PYTHONPATH=src`), added architecture documentation in `docs/models/HIERA.md`, and updated `docs/PROJECT_STATUS.md`. Training, dataset reconstruction, OSR scoring, and dataset-dependent evaluation were not executed.

## 2026-12-10 · Standard ViT regression and verification

Passed 71 canonical feature-branch tests and recorded the pending production gates, separate main Hiera verification and merge review.

## 2026-12-10 · Standard ViT pre-dataset orchestration

Added hash-bound approval and dataset verification, paired run lifecycle records, checkpoint resume, four cross-condition evaluations, CLS and native-mask diagnostics, and warmed-up synthetic GPU resource evidence.

## 2026-12-10 · Standard ViT training and paired data

Verified sample-weighted accumulation, epoch-boundary recovery, paired Parquet and annotation fixtures, and core OSR scores.

## 2026-12-10 · Standard ViT architecture verified

Added the full timm ViT and verified shared scratch initialization, regular CLS pooling and encoder updates on GPU.

## 2026-12-10 · Standard ViT research scope

Recorded the two-condition standard ViT comparison and established a canonical feature branch for dataset-independent implementation.

## 2026-12-09 - Phase 2 Recovery Audit, Permanent Workflow, & Experimental Plan

Executed read-only session recovery and Phase 2 audit across `1e7ca10`, `e28567b`, and `c48bb88` (`50/50` unit/integration tests passing in `116.616s`; `ILSVRC2012_devkit_t12.tar.gz`, `ILSVRC2012_bbox_train_v2.tar.gz`, and `ILSVRC2012_img_val.tar` verified complete; `ILSVRC2012_img_train.tar` initialized at `0/70,524` pieces / `0` B partial awaiting standalone PowerShell execution; `979.77 GB` free on `HDD`; zero active Python processes; methodology v1.2 and historical baselines untouched). Added `docs/AGENT_WORKFLOW.md` (consolidating all 20 operational workflow topics and documentation separation matrix), updated `AGENTS.md` to a concise entry point with the 11-step startup procedure and instruction precedence, added `docs/EXPERIMENT_PLAN.md` recording the approved 5-condition experimental design (`E1`–`E5`) and pending-review boundaries without implementing or training conditions, added `docs/RECOVERY_AUDIT.md`, and updated `docs/PROJECT_STATUS.md`.

## 2026-12-07

Migrated the approved 2026-12-05 record to Markdown without changing methodology v1.0. Retired the DOCX from maintenance. Added repository instructions, status tracking, directory placeholders and ignore rules.

## 2026-12-07 — v1.1

Added the source-copy and centred foreground pipeline, reproducibility policy, 60-field schema validation, tests and local reporting in 9e7cdbd. Recorded verified smoke results separately from blocked production construction.

## 2026-12-08 - v1.2

Completed the aa4f207 handover in afa16b7 with a single Arrow contract, packed final masks, SQLite recovery, selective archive reads and production checks. Verified seven unchanged RGB and mask pairs. Added regression, capacity measurement, annotation inventory and resumable transfer tools with loopback tests. Recorded eight unreadable validation members and kept production blocked. No dataset acquisition or scientific parameter changes.

## 2026-12-08 - Acquisition authorization


## 2026-12-08 - Official host connection failure

The annotation manager exhausted metadata retries before receiving data. Recorded the empty transfer state and recovery instructions. Existing validation inputs remain untouched.

## 2026-12-08 - Phase 1 Checkpoint 1 (Acquisition tooling, torrent relocation, & devkit registration)

Added `*.tgz` and `*.torrent` rules to `.gitignore`, implemented local archive `register` and cached-complete reuse in `scripts/download_imagenet.py`, added stdlib-only `scripts/download_torrent.py` (`start`, `status`, `stop`, `recheck`, `verify`) with strict bencode validation and strict-TLS BEP-19 HTTPS transport, and updated inventory/capacity modules (`src/storage.py`, `scripts/inventory_inputs.py`, `src/capacity.py`, `src/build.py`, `src/reports.py`). Relocated the `ILSVRC2012_bbox_train_v2.tar.gz` `.torrent` descriptor to `acquisition/downloads/torrents/` and registered verified `ILSVRC2012_devkit_t12.tar.gz` (`2,568,145` bytes, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`) in `acquisition/downloads/download_manifest.json`. All 33 unit and acceptance tests passed.

## 2026-12-08 - Phase 1 Checkpoint 2 (Training XML acquisition & verification)

Recorded bounded `image-net.org` HTTPS probe timeout (DNS resolved, `HEAD` timed out at 24.03s) and acquired `ILSVRC2012_bbox_train_v2.tar.gz` (`20,861,852` bytes, MD5 `9271167e2176350e65cfe4e546f14b17`, SHA-256 `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7`, `637/637` pieces, `544,546` XML files, `1,000` WNID directories, `0` unsafe members) via `scripts/download_torrent.py` strict-TLS BEP-19 HTTPS web-seed fallback, exercising live `stop`, `recheck`, `start` resume, and `verify` controls. Confirmed `download_imagenet.py verify`, `status`, and `run` reuse both Phase 1 archives without redownload.

## 2026-12-08 - Phase 1 Checkpoint 3 (Complete annotation inventory & storage capacity reconciliation)

Safely extracted `meta.mat` and `ILSVRC2012_validation_ground_truth.txt` to `acquisition/devkit/data`, verified `1,000` official WNIDs and `50,000` ordered validation labels, and completed the full training + validation XML inventory (`523,966` train eligible / `20,580` excluded / `593,173` valid boxes / `21,439` mismatched-label objects; `50,000` val eligible / `80,477` valid boxes; `1,000/1,000` WNIDs covered in both splits). Reconciled `STORAGE_ESTIMATE.json` against `HDD` free space (`986.52 GB` / `918.77 GiB`): `135.97 GB` steady-state permanent storage and `325.46 GB` streaming peak (including `154.64 GB` for `ILSVRC2012_img_train.tar` + replacement `ILSVRC2012_img_val.tar`). Exported path-sanitized aggregate files (`docs/storage/STORAGE_ESTIMATE.json`, `docs/storage/candidates_summary.json`, `docs/storage/class_distribution.csv`) and updated `docs/storage/README.md`, `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, and `docs/CHANGELOG.md`. Stopped Phase 1 cleanly ahead of large JPEG acquisition.

## 2026-12-08 - Phase 2C Checkpoint 1 (Image acquisition plan, large-transfer hardening, & R3 recovery verification)

Created `configs/images.plan.json` for `ILSVRC2012_img_train.tar` (`147,897,477,120` B, MD5 `1d675b47d978889d74fa0da5fadfb00e`, info hash `a306397ccf9c2ead27155983c254227c0fd938e2`) and `ILSVRC2012_img_val.tar` (`6,744,924,160` B, MD5 `29b22e2961454d5413ddabcf34fc5622`, info hash `5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5`, `allow_peer_wire: true`, `verify_jpegs: true`) without modifying `configs/annotations.plan.json`. Hardened `scripts/download_imagenet.py` and `scripts/download_torrent.py` (single-pass SHA-256+MD5, O(1) bitmask math, 16 MiB checkpointing, live manifest sync, `init`/`recheck` parity, resource-specific allowlists + `urljoin` redirects, Windows sharing-retry safety, and download-only BEP-3 peer-wire fallback), implemented `verify_validation_archive()` in `src/storage.py` + `--verify-validation-archive` in `scripts/inventory_inputs.py`, and added focused tests in `tests/test_download.py` and `tests/test_phase2c_images.py` (`50/50` tests passing). Recorded R3 probes (`image-net.org` HTTPS `HEAD` timeout `24.031s`; `ILSVRC2012_img_train.tar` live `archive.org` -> `dn720002.ca.archive.org` HTTP `206`; `ILSVRC2012_img_val.tar` live BEP-3 recovery preserving `1/3217` pieces / `2,097,152` B across `stop` -> `status` -> `recheck`; duplicate-writer `writer.lock` rejection with `"Another writer holds this directory"`). Pushed Checkpoint 1 ahead of full JPEG transfers.

## 2026-12-09 - Phase 2C Checkpoint 2 (Validation archive acquisition & full verification)

Acquired and verified `ILSVRC2012_img_val.tar` into `acquisition/downloads/completed/ILSVRC2012_img_val.tar` via `scripts/download_torrent.py` (`acquisition_method: torrent_peer_wire`, `3,217/3,217` pieces @ `2,097,152` B, `retry_count: 1`, `status: "complete"`): `6,744,924,160` bytes, MD5 `29b22e2961454d5413ddabcf34fc5622`, SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`, `50,000` tar file members, `50,000` unique `ILSVRC2012_val_00000001..00050000.JPEG` IDs, `50,000/50,000` Pillow `Image.verify()` + full RGB decode pass, `0` decoder warnings, and `0` decode failures. Confirmed `inventory_inputs.py --verify-validation-archive`, `download_torrent.py verify`, `download_imagenet.py verify`, and `status` all pass, historical the historical validation tar remains untouched, and `979.77 GB` (`912.49 GiB`) remains free on `HDD`. Pushed Checkpoint 2 ahead of standalone `ILSVRC2012_img_train.tar` launch.

## 2026-12-09 - Phase 2C Checkpoint 3 (Standalone training archive verification & Phase 2C stop)

Attempted detached `Start-Process` launch (`PID 8580`) for `ILSVRC2012_img_train.tar` (`147,897,477,120` B, info hash `a306397ccf9c2ead27155983c254227c0fd938e2`), confirmed tracker probe (`academictorrents.com` HTTPS, `tracker.opentrackr.org` UDP `7` complete / `1` incomplete) and job-object termination on runner shell exit, and cleanly registered `ILSVRC2012_img_train.tar` via `scripts/download_torrent.py init` (`status: "initialized"`, `0/70,524` pieces, `acquisition_method: "torrent_webseed"`, `webseed_hosts: ["archive.org"]`, `writer.lock` free, zero active downloaders). Documented exact researcher-controlled standalone PowerShell launch, monitoring, stop, recheck, resume, and verify commands (`979.77 GB` / `912.49 GiB` remaining on `HDD`) and stopped Phase 2C cleanly ahead of full training archive completion and downstream dataset construction.

## 2026-12-09 — Phase A preparation
Corrected archive routing, added production preflight and reusable geometry, mask and exposure checks. Verified seven stored instances. The historical bucket comparison is documented alongside the synthetic fixture. See [readiness](PRE_DATASET_READINESS.md).

- 2026-12-23: Recorded approved RD-016 methodology and exact pending-signoff class manifest; connected common background diagnostics across all six architectures and prepared NVMe-local acquisition/YAML runtime paths with immutable provenance. Seven focused CPU tests passed.
