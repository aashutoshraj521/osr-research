# Project status

## C0 production supervisor launched (2026-12-21)

- **Last updated** 2026-12-21 UTC.
- **Current research phase** Production supervisor running in `original_image_ingestion` with durable XML staging and SQLite run signature following successful canonical input-integrity preflight. The production run is `run_prod_c992530a1e9c`. Source-image records, full extraction and independent final verification remain pending.
- **Approved tasks** Researcher explicitly approved the existing C0 visual QC and conditional launch; all BUG-010–015 and readiness gate preconditions passed. Build `ImageNet-BBox` and `ImageNet-Instance-Foreground` with the existing approved `D:/osr_c0_v13.yaml`, native schema 1.3.0, preprocessing 1.3 and C0 + D_adapt, via the persistent scheduler. Complete strengthened verifier, descriptive foreground geometry, and aggregate results publication after construction.
- **Completed implementation** Installed and started `OSR-ImageNet-Build-v13-C0-Supervisor` using the documented independent Windows scheduler path. Live process and writer-lock evidence confirms execution, including increasing archive-read counters, a committed production signature in SQLite and durable staging files advancing in number. A local hourly completion heartbeat was created for aggregate publication and meaningful progress/blockers while the supervisor continues independently.
- **Files created or modified** External supervisor state, progress and logs under `D:/OSR-Datasets-v1.3-c0/`; `PROJECT_STATUS.md`, `CHANGELOG.md`, `DATASET_CARD.md` and `README.md` updated inside Git to reflect current launch and QC approval. Existing smoke and repaired code remain approved.
- **Commands executed** `powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action install -StartNow` (exit 0); `scripts/build_supervisor.py status --config D:/osr_c0_v13.yaml --json`; read-only `Get-CimInstance Win32_Process`, root/file and log inspection, progress JSON reads. Local device heartbeat `OSR production completion` created, ID `ffeaf002-875a-4011-83c9-224ebef14cc6`.
- **Actual measured results** Scheduler registered/enabled/running; supervisor venv launcher PID 5664 and underlying Python PID 58332, writer launcher PID 7588 and underlying Python PID 42436. Writer lock held. `run_prod_c992530a1e9c`, signature `c992530a1e9cc29bb93f2bc8fd8bdaea115dacdfad97a54d7509837250dfad9a`, no failure/retry/stall counters. Underlying writer read transfer increased from 11,993,403,559 to 155,628,901,212 B through startup archive checks, followed by creation of `state.sqlite` (32,768 B) with the exact expected signature independently queried using SQLite read-only mode. Production config written and 4,492 committed train XML files (2,301,298 B) advanced to 7,441 (3,797,234 B), then 13,906 (6,967,786 B). Supervisor reports `INGESTING`, `original_image_ingestion`, zero source rows and zero extracted instances while annotation staging proceeds. Live D free at staging check `831,628,226,560` B. Managed train/val inputs complete as recorded earlier; QC visual approval true; checked prior projection 64.28 GPU hours and live post-peak disk reserve 588.75 GiB. No completed dataset or extraction throughput claimed yet.
- **Software verification status** All six defect repairs verified by the 59 targeted tests and three final receipt/supervisor tests. Refreshed smoke (5/7 source/instance), 7/7 regression and independent full-pixel verifier passed. Scheduler install preflight repeated applicable read-only supervisor gate, exit 0. Full production verification remains pending until construction.
- **Known errors and limitations** Accepted C0 segmentation limitations and later-phase gate requirements remain tracked in BUG-008/009. No current writer error observed. Startup staging precedes committed source-image rows; prior resource measurements are estimates.
- **Pending implementation tasks** Persistent supervisor continues independent annotation staging, source ingestion, extraction and recovery; strengthened full verification and actual descriptive geometry at completion. The active device heartbeat checks progress and, when completion receipts pass, publishes sanitized aggregate counts, dispositions, integrity, resource and geometry results to GitHub. No final bucket/atlas creation or recognition training authorized.
- **Research decisions requiring approval** Production launch explicitly authorized and all gates satisfied. No outstanding launch approval. Downstream known/unknown cohort and recognition-stage decisions remain pending as previously recorded.
- **Paths to supporting files** [Supervisor runbook](BUILD_SUPERVISOR.md), [bug register](BUG_TRACKER.md), [C0 regression](storage/regression_v13_c0.json), `D:/OSR-Datasets-v1.3-c0/build_progress.json`, `D:/OSR-Datasets-v1.3-c0/supervisor_state.json`, `D:/OSR-Datasets-v1.3-c0/PROGRESS_REPORT.md`, `D:/OSR-Datasets-v1.3-c0/logs/`, `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/manual_qc_approval.json`.
- **Relevant Git commit identifiers** Repair source `e1e8dcce760f31cca53e5f13dd0fe08c4fceb5c3`; launch-gate proof checkpoint `1aa7e2d5ddf841f05d437bc9935a53cb1ea156f1` (synchronized before launch); initial launch checkpoint `1bef5b6a9fac17921b60475323c10260becf3c4a`. This durable-progress milestone is identified by its history entry.

## Final C0 readiness proofs refreshed (2026-12-21)

- **Last updated** 2026-12-21 UTC.
- **Current research phase** `readiness_verification` **COMPLETE** with all six authorized pre-extraction defects verified resolved, explicit manual QC and conditional launch approval satisfied. Production supervisor launch is the next authorized checkpoint.
- **Approved tasks** Refresh only invalidated C0 smoke, regression, strengthened verification and readiness evidence, then launch both datasets via the persistent Windows supervisor under `D:/osr_c0_v13.yaml`. Existing C0 + D_adapt, schema 1.3.0 and preprocessing 1.3 remain approved.
- **Completed implementation** Preserved the former C0 smoke as `D:/OSR-Datasets-v1.3-c0-analysis/pre_repair_smoke_243acfa/` and refreshed the canonical active smoke after the source-fingerprint changes. Matched regression and independent full-pixel verification passed. Verified the manual QC receipt and all nine original contact-sheet SHA-256 hashes, and checked the existing measured resource gate against live disk capacity.
- **Files created or modified** `docs/storage/regression_v13_c0.json`, `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md`, `docs/BUG_TRACKER.md`, `docs/RESEARCH_DECISIONS.md` (documentation). Refreshed active smoke and proof files and saved logs under `D:/OSR-Datasets-v1.3-c0-analysis/`. Repair code was committed at `e1e8dcce760f31cca53e5f13dd0fe08c4fceb5c3` before proof regeneration.
- **Commands executed** Pinned Python `-B src/build.py --config D:/osr_c0_v13.yaml --smoke`; `-B scripts/regression.py --config D:/osr_c0_v13.yaml`; `-B scripts/verify_constructed_datasets.py --config D:/osr_c0_v13.yaml --smoke --full-pixel-check --output-json D:/OSR-Datasets-v1.3-c0-analysis/pre_extraction_repair_smoke_verification.json`; `-B scripts/build_supervisor.py verify --config D:/osr_c0_v13.yaml --no-scheduler --json`; read-only approval hash and budget/disk check.
- **Actual measured results** Smoke `run_smoke_e66c6d7cd486`, five eligible sources and seven extracted instances (3 PASS, 4 FLAGGED_FOR_REVIEW), 15.47s builder duration / 29.14s wall, exit 0. Regression 7/7 SAM determinism and diagnostics matched (18.65s wall, exit 0; zero DINOv2). Independent smoke verifier checked all seven with zero annotation, source, disposition, morphology metadata, geometry, PNG/mask, RGB or FK errors (9.48s wall, exit 0). Supervisor verify passed, prospective production run `run_prod_c992530a1e9c`, no active writer, no registered task, no issues. Previously measured canonical 64.28 GPU hours and 199,467,092,522 B peak remain within approval; live free `831,635,214,336` B, projected post-peak reserve `632,168,121,814` B (588.75 GiB), exceeding 100 GiB. Current capacity estimator also passed. Managed training/validation inputs remain complete — training `147,897,477,120` B / 70,524 pieces, validation `6,744,924,160` B / 3,217 pieces. Final eligible shape counts unchanged at 573,036 originals and 672,578 boxes.
- **Software verification status** 59 affected tests passed (123.429s), final three affected receipt/supervisor checks passed (5.600s), newly regenerated applicable C0 smoke, regression, strengthened verifier and supervisor verify all passed. Prior resource benchmark and unrelated model checks reused. No full-dataset completion result yet.
- **Known errors and limitations** Six authorized issues are verified resolved. Accepted raw segmentation limitations and separately tracked operational/downstream constraints remain. Manual QC gate satisfied. Full production verification and actual geometry remain to be measured.
- **Pending implementation tasks** Install/start the named independent supervisor, verify live process identity and progress/checkpoint state, maintain read-only monitoring and allow the supervisor to perform full strengthened verification/geometry on completion; publish aggregate results and sync GitHub. No final bucket, atlas or recognition training activity authorized.
- **Research decisions requiring approval** Launch approval satisfied under the explicit conditional researcher response at 07:40 UTC; all specified preconditions now pass. Future cohort and training decisions remain pending separately.
- **Paths to supporting files** [C0 regression](storage/regression_v13_c0.json), [bug register](BUG_TRACKER.md), [supervisor runbook](BUILD_SUPERVISOR.md), `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0/passed.json`, `D:/OSR-Datasets-v1.3-c0-analysis/pre_extraction_repair_smoke_verification.json`, `D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json`, `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/manual_qc_approval.json`.
- **Relevant Git commit identifiers** Repaired source `e1e8dcce760f31cca53e5f13dd0fe08c4fceb5c3`, prior baseline `243acfa66b85df75d72759a37b08fe0300a11a9c`. Refreshed readiness checkpoint identified by this history entry.

## Pre-extraction repairs verified and manual QC approved (2026-12-21)

- **Last updated** 2026-12-21 UTC.
- **Current research phase** `readiness_verification`: BUG-010–015 targeted repairs and regression verification complete; visual QC explicitly approved. Refresh of source-fingerprint-dependent C0 smoke/regression/readiness proofs pending before production launch. The existing canonical inventory and resource projection remain valid.
- **Approved tasks** Resolve the six defects without scientific methodology changes, conduct consolidated targeted verification, reuse the existing 84-instance QC sample, construct the two permanent datasets after all gates pass, and continue the persistent supervisor through independent final verification, descriptive geometry analysis and aggregate publication. Researcher explicitly approved visual QC and conditionally authorized launch at 07:40 UTC. No final bucket/atlas fitting or recognition training is authorized.
- **Completed implementation** Mutually exclusive empty/success/failure and duplicate/quarantine reconciliation; canonical independent source/box/class/digest checks; final method/config/schema/checkpoint/inventory/run binding; pre-clamp nonpositive box rejection; durable content-hashed construction, verifier and geometry receipts with recovery on stale evidence; shared C0 component/area/radius/packed-mask checks. See [BUG_TRACKER.md](BUG_TRACKER.md) for issue-specific proof. The supervisor disables its scheduled task after successful final verification. The nine original visual QC sheets and historical benchmark were reused.
- **Files created or modified** `src/{build,source_geometry,storage,reports,instance,completion}.py`, `scripts/{verify_constructed_datasets,build_supervisor}.py`, `tests/{test_pipeline,test_verify_constructed_datasets,test_build_supervisor,test_completion}.py`, `docs/{BUG_TRACKER,BUILD_SUPERVISOR,RESEARCH_DECISIONS,PROJECT_STATUS,CHANGELOG}.md`. External: `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/manual_qc_approval.json`, updated manual sign-off in the existing QC summary, and targeted test log. Approved schema/config/methodology retained.
- **Commands executed** Ordered startup inspection (Git identity/status/fetch, mandatory documents, code, live process/lock/manifest/disk checks); pinned Python with `PYTHONPATH=src;tests;scripts` ran `-B -m unittest test_pipeline test_v13_recovery test_verify_constructed_datasets test_build_supervisor test_completion test_readiness -v`; after final stale-part cleanup/timeout hardening, focused `-B -m unittest test_completion test_build_supervisor.BuildSupervisorIntegrationTests.test_four_phases_progress_reporting_and_post_extraction_automation -v`. Read finalized inventory, compared canonical XML SHA-256 hashes, checked audited Parquet cardinalities, bound manual QC approval to all nine sheet hashes. `git diff --check` passed.
- **Actual measured results** Targeted suite first attempt 58 tests (12 errors from one writer accounting expression and one incorrect early verifier status); corrected both, then **59/59 PASS** (123.429s, exit 0). Final affected completion/supervisor regression **3/3 PASS** (5.600s, exit 0). Official raw-invalid targets in both verified XML archives zero, with matching verified digests; audited train `523,115/592,214` and validation `49,921/80,364` sources/boxes unchanged. Approved nine QC panels, 84 instances, summary `manual_review_performed: true`. Archive state complete (training `147,897,477,120` B / `70,524` pieces, validation `6,744,924,160` B / `3,217` pieces; previously verified digests in acquisition report). Download lock free, no active production writer, `D:` prior runtime check `831,637,843,968` B free. Previously measured C0 budget `64.28h`, peak `199,467,092,522` B; no repeat benchmark.
- **Software verification status** All six defect-specific regressions passed, including mixed empty/nonempty production-shaped case, XML/class/box tampering, wrong methodology, raw invalid geometry, incomplete/stale/compaction/content receipt tests and inconsistent dilation/component/mask metadata. BUG-010–015 marked `Verified resolved`. Scope is the targeted construction/verification/recovery software test suite, not full production results. Original 212-test C0 baseline retained for unaffected areas. Current source changes invalidate the active smoke proof; refresh before launch.
- **Known errors and limitations** Accepted C0 segmentation limitations (BUG-008) persist, visual review gate is approved. BUG-005/006 nonblocking operational issues and BUG-009 later-stage constraints retained. Final measured full-set construction and verification, actual foreground geometry and distinct-instance dispositions remain pending.
- **Pending implementation tasks** Preserve historical active smoke checkpoint and regenerate proof in canonical smoke location; refresh C0 regression and strengthened real smoke verifier, supervisor readiness, then launch persistent C0 supervisor and confirm real writer progress. On completion verify both receipts, publish aggregate dataset/geometry results, update status and sync GitHub. Final bucket fit, training and atlas generation remain out of scope.
- **Research decisions requiring approval** Manual QC and conditional production launch approved; no redundant confirmation required if readiness passes. Downstream cohort, known/unknown class split, training and related gates remain pending separately. RD-010 remains open.
- **Paths to supporting files** [bug tracker](BUG_TRACKER.md), [supervisor runbook](BUILD_SUPERVISOR.md), [research decisions](RESEARCH_DECISIONS.md), `D:/OSR-Datasets-v1.3-c0-analysis/pre_extraction_repair_tests.log`, `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/manual_qc_approval.json`, [dataset verification](DATASET_VERIFICATION_REPORT.md).
- **Relevant Git commit identifiers** Starting checkpoint `20dedf879aaa41a42bbca2e4534b9324c7dc48f1` synchronized at task start; C0 baseline `243acfa66b85df75d72759a37b08fe0300a11a9c`. Repair checkpoint recorded by its Git history entry.

## Focused pre-extraction milestone review (2026-12-21)

- **Last updated** 2026-12-21 UTC.
- **Current research phase** `readiness_verification` focused review complete. Production construction is **ON HOLD**. The approved C0 migration's software, smoke, regression and resource evidence remains valid. The independent final dataset integrity/recovery gaps recorded as BUG-010–015 require researcher review and targeted remediation/verification before launch. Manual visual QC remains pending. Original-image ingestion, full foreground extraction, final production verification and recognition training have not started.
- **Approved tasks** Review acquisition-to-foreground construction architecture and unresolved bugs, record evidence and recommendations without repairs, establish permanent research-decision tracking, update status/changelog, and synchronize documentation. Recognition implementation review and production/training execution are outside this milestone.
- **Completed implementation** Documentation only. Reviewed production paths from canonical archive/inventory through XML/decode/EXIF and independent HQ-SAM 2 prompts, C0 component retention, adaptive dilation, native RGB/packbits serialization, duplicate disposition, SQLite/Parquet publication and supervisory recovery. Reused prior verification at the unchanged source baseline. Exercised newly identified gaps with isolated files and in-memory production cardinality substitutions. Recorded BUG-010–015, updated unresolved BUG-005/006/008/009 with disposition and impact, and added RD-001–010 with research rationale, evidence, approvals and open questions. Updated mandatory startup, documentation and decision maintenance rules.
  - **Acquisition and source mapping** — The four managed archive entries remain complete and the previous full acquisition audit covers tar/JPEG identity and safe archive structure. `src/storage.py::inventory` selects the canonical archives under the verified inventory, checks counts/unique source IDs and maps training WNIDs from validated class tar stems and validation labels by official ordered devkit index. `ingest` preserves source XML/JPEG bytes with hashes. `parse` preserves accepted target-box order and original ordinal, and `source_geometry` gives decode and projection a common EXIF-oriented frame. Existing cohort evidence is retained. The newly reproduced malformed-box edge case is BUG-013, and independently verifying published box provenance is BUG-011.
  - **Inference and foreground retention** — The prior C0 checkpoint and method-aware smoke/regression bind the pinned HQ-SAM 2 model and zero DINOv2. `Models.encode` uses one source image, `extract` submits independent target boxes, asserts native mask dimensions, C0 raw/filtered equality, and retained-mask subset of expanded mask. `expand` selects the adaptive radius by retained native area. No contradictory evidence requiring replay of these verified operations was found. Raw-mask quality and manual QC remain BUG-008; published expansion/retention metadata verification is BUG-015.
  - **Native PNG/mask serialization** — `extract` composes original RGB only at explicit foreground membership, then asserts tight bounds, pixel count, pack/unpack equivalence and reconstruction of the full native expanded mask. `storage.png` validates PNG roundtrip. `reports.check_pixels` independently verifies original-relative pixels and geometry. Prior full-pixel smoke and regression evidence establish the exercised normal path, including genuine black membership and recovery of the C2-rejected components. BUG-010/011/012/015 concern the independent acceptance gate rather than a demonstrated defect in the saved original smoke pixels.
  - **Duplicate handling** — `duplicate_index` uses five disjoint dHash bands for Hamming-distance ≤4 candidates, plus exact source digest and official split for quarantine. `review` checks overlap/containment and mask IoU, confirms redundant same-label boxes only when original boxes and final masks agree exactly, retains master metadata, and updates active membership. Unresolved near-source or within-source candidates require review after construction. Source partition membership is preserved; there is no new evidence of duplicate disposition corruption in the existing smoke.
  - **Metadata and configuration** — `reports.audit` streams Zstandard Parquet and compares published instance rows and decoded packed masks to the SQLite records before compaction. Existing strategy-aware launch and smoke-proof tests remain valid. New independent verifier acceptance defects BUG-010/011/012/015 leave the final gate incomplete despite that writer-side checking.
  - **Interruption recovery** — Source copies and PNGs are atomically replaced, instances checkpoint in SQLite, existing outputs verify before reuse, and masks rehydrate from Parquet after compaction. Existing targeted interruption/recovery tests cover source and foreground publication, metadata recovery and resume near finalization. BUG-014 adds a distinct issue at the supervisor completion boundary, reproduced without interrupting a live process.
- **Files created or modified** `docs/RESEARCH_DECISIONS.md` (new), `docs/BUG_TRACKER.md`, `AGENTS.md`, `docs/AGENT_WORKFLOW.md`, `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md`. No source, script, schema, config, experimental plan or frozen implementation specification modifications. Probe artifacts lived in disposable temporary directories or memory.
- **Commands executed** Startup Git identity/status/branch/log/fetch/comparison, authoritative document reads, `rg` source and test inspection, sibling `test-research` read-only Git/evidence inspection, `Get-CimInstance Win32_Process`, `Get-PSDrive D`, `Get-ChildItem`/`Get-Item` of completed and partial downloads and production destination, `Get-ScheduledTask`, manifest/config/QC JSON reads, `scripts/download_torrent.py status`, and targeted inline Python probes using `../test research/.venv/Scripts/python.exe -B -` and `PYTHONPATH=src;tests;scripts`. Probes invoked `verify_constructed_datasets`, `_build_synthetic_v13_dataset`, `storage.parse` and `_is_build_complete_on_disk`; exact inputs/outputs and fixture substitutions appear in BUG-010–015. First fixture setup attempt exited 1 (`OSError: Unexpected end of stream` reading irrelevant synthetic bounding-box columns); repeat used minimal audited ID tables and completed. Git formatting, staged-file and synchronization checks precede the documentation commit.
- **Actual measured results** Acquisition manifest shows all four managed inputs complete with matching disk lengths and no partial payloads. Training `147,897,477,120` B, `70,524/70,524` pieces, SHA-256 `b08200a27a8e34218a0e58fde36b0fe8f73bc377f4acea2d91602057c3ca45bb`; validation `6,744,924,160` B, `3,217/3,217` pieces, SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0` (previously verified digests, no new full hashing). Train XML `20,861,852` B and devkit `2,568,145` B. Previous separately verified validation XML `2,221,290` B. Prior audited cohort `573,036` sources/`672,578` boxes. Runtime check found zero active Python processes, download `writer_lock_held: false`, `D:` free `831,637,843,968` B (~774.52 GiB); C0 supervisor task unregistered, destination contains only `smoke-v1.3-c0`. QC summary `manual_review_performed: false`. Targeted evidence: one legitimate empty rejected by production verifier; tampered class/ordinal/box and retention/dilation metadata each passed seven-instance full-pixel smoke verification; historical C2 accepted under C0 config in production verifier with one-box count/ID substitutions; zero-width upper-edge XML accepted as one-pixel-wide box; completion predicate returned true with two reports and no dataset files. These are isolated fault-injection reproductions, with no observed production corruption.
- **Software verification status** Baseline `243acfa66b85df75d72759a37b08fe0300a11a9c` had 212/212 tests passed (`458.872s`), seven-instance real C0 smoke/regression and full pixel audit passed, independent reviewer shards and 7/7 challenger probes passed, C0 readiness and resource gate passed (`64.28` projected hours versus 125h cap). None of these verified resolved issues was re-tested here. New targeted probes completed as recorded (Python process exit 0 for completed probe calls, with expected negative/false-acceptance results). An inline documentation check passed all 10 stable decision IDs and required record headings, 15 bug records, new local decision links and the 13 milestone fields. `git diff --check` passed. No implementation fixes or full suite rerun. Existing evidence establishes the tested normal extraction path, while new findings expose final-gate and failure scenarios. A further broad architecture audit is unnecessary on this baseline. A focused review and verification of approved repairs is required before launch, particularly BUG-011 and BUG-010/012/014/015.
- **Known errors and limitations** BUG-011 critical (final instance and class provenance false acceptance); BUG-010/012/014/015 high (empty accounting, final method binding, recovery receipt and retention-metadata checks); BUG-013 medium (degenerate raw-box validation). BUG-005/006 remain non-blocking operational defects with documented workarounds. BUG-008 is an accepted segmentation trade-off plus pending visual QC. BUG-009 records deferred downstream validation and design constraints outside scope. See the [central register](BUG_TRACKER.md) for root causes and recommended solutions.
- **Pending implementation tasks** Review findings with researcher. Resolve and run focused tests of approved fixes, re-establish any smoke/proof invalidated by code changes, reconcile XML eligibility against audited identities, validate production completion receipts and quality checks, and update the bug register only on demonstrated verification. After visual sign-off and explicit launch approval, construct and verify production datasets under the approved C0 policy; review distinct-instance and cross-split duplicate candidates before downstream use. Continue with cohort/bucket/atlas/training gates only when authorized.
- **Research decisions requiring approval** Review proposed defect resolutions, manual QC sign-off for the 84 selected C0 instances across nine sheets, explicit production launch authorization. Later decisions include unresolved duplicate disposition, any dog-breed text-to-WNID conversion (strict exclusions remain active), known/unknown WNIDs, matched cohorts and architecture-specific exposure/recipes, final bucket bank and resource/stage approvals. Existing C0 + D_adapt and E1–E5 approvals stand. The background-removal OSR hypothesis remains open, RD-010.
- **Paths to supporting files** [Research decisions](RESEARCH_DECISIONS.md), [bug tracker](BUG_TRACKER.md), [acquisition verification](DATASET_VERIFICATION_REPORT.md), [C0 regression](storage/regression_v13_c0.json), [foreground comparison](FOREGROUND_FILTERING_REVIEW.md), [workflow](AGENT_WORKFLOW.md), `D:/OSR-Datasets/inventory/verified.json`, `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/qc_quantitative_summary.json`, `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/visuals/`, `D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json`.
- **Relevant Git commit identifiers** Review source baseline `243acfa66b85df75d72759a37b08fe0300a11a9c` (HEAD matched origin/main after fetch before review); prior acquisition `35805ce`, native geometry/dynamic approval `aacc778`, historical C2 review `e29a3d1`, exploratory five-way evidence `test-research` `b81bb69d6576aa0dab419d838a53258abc260dcb`. This documentation milestone's commit is identified by its Git history entry and final handoff.

## Production migration to `C0 + D_adapt` (`v1.3`), zero-DINOv2 extraction, centralized bug tracking, and supervisor readiness (2026-12-21)

- **Last updated** 2026-12-21 UTC.
- **Current research phase** `readiness_verification` **COMPLETE & PASSED** under approved **`C0 + D_adapt`** (`preprocessing_version = "1.3"`, schema `1.3.0`, `D:/osr_c0_v13.yaml`, `gate_passed: true` at `64.28` projected GPU hours `<= 125.0h` and `588.72 GiB` remaining reserve `>= 100 GiB`); `original_image_ingestion`, `foreground_extraction`, and `final_dataset_verification` **NOT STARTED (ON MANUAL QC HOLD)** pending explicit researcher visual review (`manual_review_performed: false`) of the `9` C0 contact sheets (`D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/visuals/`) and launch authorization. Zero recognition-model training, final bucket fitting, or class-noise atlas publication started.
- **Approved tasks** Migrate production foreground extraction from `C2 + D_adapt` (`316.78h`) to researcher-approved `C0 + D_adapt` (all-component pass-through + adaptive dilation, zero DINOv2 during extraction), update metadata schema/versioning (`preprocessing_version = "1.3"`, truthful C0 metadata, backward-compatible `"1.2"`/`1.2.0` reading), implement method-aware regression/readiness/supervisor C0 proofs rejecting historical C2 proofs, execute real-data C0 smoke/benchmark/QC/supervisor verification (Steps 1–9), create centralized `docs/BUG_TRACKER.md`, enforce permanent bug-tracking policy in `AGENTS.md` and `docs/AGENT_WORKFLOW.md`, and update authoritative documentation.
- **Completed implementation**
  - **M1 (Core C0 engine, schema & provenance)**: Updated `src/vision.py` (`SAM_HASH`, `expected_hashes(filtering_strategy)`, `Models(..., filtering_strategy="C0")` with `self.net = None` and zero `timm`/DINOv2 load, `filter_mask` C0 pass-through asserting `filtered_mask == raw_mask` + bbox-cropped CC diagnostics & global-foreground-cropped EDT), `src/instance.py` (`extract`/`verify`/`diagnose_instance` enforcing C0 invariants and skipping `embeddings.npz`), `src/build.py` (binding `methodology` / `methodology_sha256` and rejecting C2 in production), `src/readiness.py`, `src/reports.py`, `src/storage.py` (accepting `"1.2"` & `"1.3"`), `src/capacity.py` (SAM-only hash check & C0 `64.40h` projection), `configs/METADATA_SCHEMA.json`, and `configs/production.yaml`. Preserved `DINO`, `ARCH`, `HASH`, `prepare()`, `expand()`, historical `smoke*` baselines, DINOv2 weights on disk, and `src/dinov3/` downstream recognition untouched.
  - **M2 (Method-aware verification, supervisor & C0 config)**: Created external `D:/osr_c0_v13.yaml` (`D:/OSR-Datasets-v1.3-c0`, `smoke-v1.3-c0`), updated `src/standard_vit/study.py` (`SCHEMA_1_3_C2_SHA256` + `"1.3"` C0 support), `scripts/regression.py` (C0 SAM determinism vs `smoke-v1.3`, `D_adapt` verification, `docs/storage/regression_v13_c0.json`), `scripts/build_supervisor.py` & `scripts/install_build_supervisor.ps1` (`OSR-ImageNet-Build-v13-C0-Supervisor`, strict C0 provenance & C2 proof rejection), `scripts/verify_constructed_datasets.py`, `scripts/verify_resnet50_smoke_v13.py`, `scripts/benchmark_v13.py`, `scripts/qc_sample_v13.py`, `scripts/measure_storage.py`, and `scripts/analyze_geometry.py`.
  - **M3 (Unit fixtures & real-data Steps 1–9)**: Updated unit/integration tests across `tests/test_{pipeline,build_supervisor,v13_recovery,verify_constructed_datasets,standard_vit,production_approval,resnet50_dynamic,readiness}.py` and executed full real-data C0 Steps 1–9 (`2026-12-21`).
  - **M4 (Bug tracker, policy & docs)**: Created [`docs/BUG_TRACKER.md`](BUG_TRACKER.md) (`BUG-001`..`BUG-009` across all OSR subsystems), updated `AGENTS.md` and `docs/AGENT_WORKFLOW.md` with permanent bug-tracking policy and `v1.3` (`C0 + D_adapt`), and updated `docs/IMPLEMENTATION_RECORD.md` (`v1.12`), `docs/DATASET_CARD.md`, `docs/BUILD_SUPERVISOR.md`, `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md`, and `README.md`.
- **Files created or modified** Repository files: `src/{vision,instance,build,readiness,reports,storage,capacity}.py`, `src/standard_vit/study.py`, `configs/{METADATA_SCHEMA.json,production.yaml}`, `scripts/{regression,build_supervisor,verify_constructed_datasets,verify_resnet50_smoke_v13,benchmark_v13,qc_sample_v13,measure_storage,analyze_geometry}.py`, `scripts/install_build_supervisor.ps1`, `tests/test_{pipeline,build_supervisor,v13_recovery,verify_constructed_datasets,standard_vit,production_approval,resnet50_dynamic,readiness}.py`, `docs/storage/regression_v13_c0.json`, `docs/BUG_TRACKER.md` (new), `AGENTS.md`, `README.md`, `docs/{AGENT_WORKFLOW,IMPLEMENTATION_RECORD,DATASET_CARD,BUILD_SUPERVISOR,PROJECT_STATUS,CHANGELOG}.md`. External files (outside Git): `D:/osr_c0_v13.yaml`, `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0/`, `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/`, and `D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json`.
- **Commands executed**
  - Ordered real-data C0 Steps 1–9 (`..\test research\.venv\Scripts\python.exe -B`): `src/build.py --config D:/osr_c0_v13.yaml --smoke`, `scripts/regression.py --config D:/osr_c0_v13.yaml`, `scripts/check_ablation.py D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0`, `src/build.py --config D:/osr_c0_v13.yaml --estimate-storage`, `scripts/verify_constructed_datasets.py --config D:/osr_c0_v13.yaml --smoke --full-pixel-check`, `scripts/verify_resnet50_smoke_v13.py --config D:/osr_c0_v13.yaml --smoke-dir D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0 --legacy-smoke-dir D:/OSR-Datasets-v1.2/smoke-v1.2`, `scripts/qc_sample_v13.py --config D:/osr_c0_v13.yaml --output-dir D:/OSR-Datasets-v1.3-c0-analysis/qc_sample`, `scripts/benchmark_v13.py --config D:/osr_c0_v13.yaml --output D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json`, and `scripts/build_supervisor.py verify` (both `D:/osr_c0_v13.yaml` and C2 rejection check on `D:/osr_v13.yaml`).
  - Executed Gate 1 (`unittest discover -s tests -v`, read-only smoke/ResNet-50/supervisor-verify/PS1 checks) and Gate 2 (Reviewer Shard A, Reviewer Shard B, Empirical Challenger `7/7` probes) on the final M1–M4 tree, and `git diff --check`.
- **Actual measured results**
  - **Step 1 (`--smoke`)**: `exit 0` (`16.17s`), `run_smoke_140bdb312243`, `5` eligible / `7` extracted (`PASS=3`, `FLAGGED_FOR_REVIEW=4`, `radius_1=3`, `radius_2=4`), `2,552,944` B (`passed.json`), seed `42`, zero DINOv2 (`weights` contains `sam2.1_hq_hiera_large.pt` only).
  - **Step 2 (`regression.py`)**: `exit 0`, `7/7` matched, `zero_dinov2: true`, `sam_determinism_matched_instances: 7` vs `smoke-v1.3`, `44.3%` square-padding pixel savings, recovered C2-rejected components on `ILSVRC2012_val_00000293__box_00` (`17723` raw == filtered, `18531` vs `18515` expanded) and `ILSVRC2012_val_00008496__box_00` (`177564` raw == filtered, `179322` vs `179309` expanded), P1 provenance attached (`0.867695` mIoU, `0.892546` Boundary F1, `64.40h` projection).
  - **Step 3 (`check_ablation.py`)**: `exit 0`, `Verified 7 instances from 5 sources (schema 1.3.0)`.
  - **Step 4 (`--estimate-storage`)**: `exit 0`, SAM-only `898,844,313` B, `projected_low_localized_hours: 64.5` (`<= 125.0`, `within_budget: true`), `135,968,284,384` B steady / `170,821,842,283` B peak vs `831,648,186,368` B free, `fits_on_destination: true`.
  - **Step 5 (`verify_constructed_datasets.py --smoke --full-pixel-check`)**: `exit 0`, `SMOKE_VERIFIED`, `passed: true`, `0` integrity/bounds/RGB/C0/empty/FK errors.
  - **Step 6 (`verify_resnet50_smoke_v13.py`)**: `exit 0`, `legacy_square_parity_passed: true` (`5` exact parity + `2` C2-rejected component instances satisfying `c0_fg >= c2_fg`), `56` matched augmentation cases (`E1`–`E5`, `8` epochs), `all_e3_e4_e5_parity_passed: true`, `passed: true`.
  - **Step 7 (`qc_sample_v13.py`)**: `exit 0`, `stage_a_pool: 200` (`100` val + `100` train, `198` sources, `170` WNIDs, `mean_pred_iou: 0.907373`), `stage_b_selected: 84` (`41` val + `43` train, `84` sources, `76` WNIDs, `9` 4-panel contact sheets under `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/visuals/`, `zero_dinov2: true`, `auto_excluded_count: 0`, **`manual_review_performed: false`**).
  - **Step 8 (`benchmark_v13.py` -> `D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json`)**: `exit 0`, **`gate_passed: true`**, `zero_dinov2: true`, `dinov2_features_s: 0.0`, `filter_mask_total_s: 1.1595s`, `extract_total_s: 17.7561s`, `peak_allocated_mb: 1615.12`, `peak_reserved_mb: 1836.0`, **`projected_construction_gpu_hours: 64.28`** (`<= 125.0`, `gpu_hours_within_budget: true`), `projected_full_verification_hours: 5.3`, `steady_state_permanent_bytes: 159,674,164,617`, `peak_simultaneous_disk_bytes: 199,467,092,522`, `remaining_free_after_peak_bytes: 632,135,255,510` (`~588.72 GiB` >= `100 GiB`, `free_reserve_ok: true`).
  - **Step 9 (`build_supervisor.py verify`)**: `D:/osr_c0_v13.yaml` **PASSED** (`exit 0`, `expected_run_id: "run_prod_717ff824eb8d"`, `remaining_reserve_bytes: 660,816,005,781`, `writer_lock_held: false`, `scheduled_task.registered: false`, `issues: []`); `D:/osr_v13.yaml` **REJECTED** (`exit 1`, `config_valid: false`, `smoke_valid: false`, `preflight_ok: false`).
  - **Final Gate 1 & Gate 2 Verification (`2026-12-21`)**: Gate 1 full `unittest discover -s tests -v` **`212/212` PASS** (`458.872s`, `0` failures, `0` errors, `0` skips) plus read-only smoke/ResNet-50/supervisor-verify/PS1 checks **PASS**; Gate 2 Reviewer Shard A **PASS**, Reviewer Shard B **PASS**, and Empirical Challenger `7/7` probes **PASS**.
- **Software verification status** Real-data C0 Steps 1–9 (`gate_passed: true` at `64.28` GPU hours), final Gate 1 (`212/212` PASS, `0` skips, `458.872s`, plus read-only smoke/ResNet-50/supervisor-verify/PS1 checks), and final Gate 2 (Reviewer Shard A, Reviewer Shard B, Empirical Challenger `7/7` probes) all **PASSED** on the final tree (`BUG-001`..`BUG-004` and `BUG-007` transitioned to `Verified resolved` in [`docs/BUG_TRACKER.md`](BUG_TRACKER.md)). `OSR-ImageNet-Build-v13-C0-Supervisor` remains unregistered/unlaunched pending manual visual QC sign-off (`manual_review_performed: false`).
- **Known errors and limitations** See [`docs/BUG_TRACKER.md`](BUG_TRACKER.md) for the centralized project-wide bug register (`BUG-001`..`BUG-004` & `BUG-007` `Verified resolved`; `BUG-005`, `BUG-006`, `BUG-008`, `BUG-009` `Confirmed`). Active blocker for full production launch: `manual_review_performed: false` across the `9` C0 QC contact sheets (`D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/visuals/`), and raw-mask unwanted-fragment retention (`~3.85%` Tier-1 failure rate, `+685` ref-bg px vs P5) inherent to `C0 + D_adapt`.
- **Pending implementation tasks** Commit and push verified M1–M4 changes to `origin/main`, obtain explicit researcher manual QC review & launch authorization, and only then install/start `OSR-ImageNet-Build-v13-C0-Supervisor` (`powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action install -StartNow`).
- **Research decisions requiring approval** (1) Complete manual visual review of the `9` C0 QC contact sheets (`D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/visuals/`) and authorize production supervisor launch; (2) Remaining downstream experimental/cohort approvals (`E5` noise/resampling/exposure/bucketing parameters and OSR known/unknown WNID split).
- **Paths to supporting files** [`docs/BUG_TRACKER.md`](BUG_TRACKER.md), [`docs/IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md), [`docs/DATASET_CARD.md`](DATASET_CARD.md), [`docs/BUILD_SUPERVISOR.md`](BUILD_SUPERVISOR.md), [`docs/storage/regression_v13_c0.json`](storage/regression_v13_c0.json), `D:/osr_c0_v13.yaml`, `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0/passed.json`, `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/qc_quantitative_summary.json`, `D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json`.
- **Relevant Git commit identifiers** Base `HEAD == origin/main == aa3d10cf828497fef037c8fcc45e901116404802`; M1–M4 `C0 + D_adapt` production migration, bug tracker, and documentation checkpoint follows `aa3d10cf828497fef037c8fcc45e901116404802`.

## Efficient foreground component filtering selection (2026-12-21)

- **Last updated** 2026-12-21 UTC.
- **Current research phase** Exploratory component-filtering method selection complete in `test-research`. Researcher decision pending. Production launch remains halted at R3.8 and manual QC hold.
- **Approved tasks** Compare P1–P5 using preserved foreground evidence and exact benchmark subset, publish aggregate evidence for review, preserve current finalized methodology and budget.
- **Completed implementation** Experimental geometry and separate frozen Small encoder calibration, before/after adaptive dilation plus historical P1/P2/P5 parity, primary 130 verified instances from non-calibration sources, full 153-instance retrospective analysis, 88 unambiguous held-out secondary labels, paired grouped confidence intervals and 12 representative visuals. Reused all 2,352 raw instance masks. Tested 128 sources and 147 boxes (631-component maximum) in isolated production-equivalent native extraction and audit for all five candidates.
- **Files created or modified** [Aggregate review](FOREGROUND_FILTERING_REVIEW.md), `docs/PROJECT_STATUS.md` and `docs/CHANGELOG.md`. All experiments, scripts and numerical records are in `test-research`.
- **Commands executed** In `test-research`, ran `scripts/foreground_filtering.py`, `scripts/foreground_filtering_visuals.py`, `scripts/benchmark_foreground_filtering.py --wait-quality` and `scripts/verify_foreground_filtering.py` using the existing CUDA Python environment. Production source modules were imported for the timed scratch benchmark.
- **Actual measured results** P1/P2/P3/P4/P5 project 64.40/64.53/66.48/94.86/283.53 hours respectively. P1 vs P5 verified held-out mIoU 0.867695 vs 0.867584, boundary F1 0.892546 vs 0.891894, recall 0.937303 vs 0.937080, component F1 0.724638 vs 0.724409, and failure rate 3.85% for both. P1 estimate leaves 588.33 GiB free, with 4.92× speedup against the historic 316.78-hour reference.
- **Software verification status** Targeted geometry and guard fixtures passed, checked historical per-instance scores match exactly, five subset native-output and pixel audits passed, no unrelated readiness suite rerun.
- **Known errors and limitations** P2 discards genuine disconnected parts. P3 and P4 lack demonstrated improvement over P1. P1 preserves additional background fragments. Verified mask cohort previously informed method selection; difficult strata are small; downstream OSR effects and full-build throughput remain uncertain.
- **Pending implementation tasks** Await approval of a selected candidate. Applicable versioned production implementation and verification may follow approval. Production extraction, recognition training and final dataset verification have not started.
- **Research decisions requiring approval** Recommend P1 (C0 + D_adapt) based on foreground preservation, comparable measured segmentation and projected resource fit. Final methodological decision and proposed comparison margins require researcher approval. Current approved P5 and 125-hour/100-GiB gates remain authoritative.
- **Supporting evidence** [Aggregate report](FOREGROUND_FILTERING_REVIEW.md) and [experimental evidence commit](https://github.com/aashutoshraj521/test-research/commit/b81bb69d6576aa0dab419d838a53258abc260dcb).
- **Relevant Git commits** Production base `e29a3d1152a86e3585b8698b6116988025b0f27f`; experimental calibration `66d4f9b`; completed evidence `b81bb69d6576aa0dab419d838a53258abc260dcb`.

## R1–R4 v1.3 profiling proof, R3.8 re-verification halt, external 4-phase report, and `/learn` assessment (2026-12-18)

- **Last updated** 2026-12-18 UTC (`2026-12-18T12:04:18Z`; Gate 1 verification executed `2026-12-18T11:40:25Z`–`2026-12-18T12:02:30Z`).
- **Current research phase** `readiness_verification` **COMPLETE (GATED AT R3.8)**; `original_image_ingestion`, `foreground_extraction`, and `final_dataset_verification` **NOT STARTED (HALTED AT R3.8 & MANUAL QC HOLD)**. All `202/202` unit tests, R3 Steps 1–7, and `build_supervisor.py verify` pass with zero `src/`/`scripts/`/`tests/`/`configs/` modifications; R3.8 (`scripts/benchmark_v13.py`) enforces a hard halt (`316.78` projected GPU hours > `125.0` cap, with R1 profiling proving a `199.20`-GPU-hour floor in DINOv2 `forward_features(x)` alone under frozen `C2 + D_adapt`); `OSR-ImageNet-Build-v13-Supervisor` remains unregistered/unlaunched and manual QC review remains unperformed (`manual_review_performed: false`); zero recognition-model training, final bucket fitting, or class-noise atlas publication started.
- **Approved tasks** Execute R1 (investigate strictly output-identical speedups under frozen `C2 + D_adapt` and `<= 125.0` GPU-hour / `>= 100 GiB` reserve gates, re-run full `202`-test suite and R3 Steps 1–8 + `build_supervisor.py verify`), R2 (enforce manual QC hold before `OSR-ImageNet-Build-v13-Supervisor` launch), R3 (publish external 4-phase `D:/OSR-Datasets-v1.3/PROGRESS_REPORT.md` and `docs/PROJECT_STATUS.md` + `docs/CHANGELOG.md` checkpoint), and R4 (complete `/learn` customization assessment without modifying Antigravity configuration files).
- **Completed implementation**
  - Completed read-only R1 profiling on the exact `128`-source / `147`-box `benchmark_v13.py` subset (`NVIDIA RTX 4000 Ada Generation`) and output-identity tests (`20` multi-component boxes / `186` components + `batch=32` check), proving `<= 125.0` GPU hours is mathematically unachievable under frozen `C2 + D_adapt` (`199.20` GPU hours in DINOv2 `forward_features` CUDA compute alone) and leaving `src/*.py` untouched.
  - Re-ran and passed the full `202`-test unit/integration suite, R3 Steps 1–7, and `build_supervisor.py verify --config D:/osr_v13.yaml --no-scheduler --json`, and confirmed the R3.8 hard halt via fresh `scripts/benchmark_v13.py` (`D:/OSR-Datasets-v1.3-analysis/resource_recalc_v13.json`).
  - Created external 4-phase progress report `D:/OSR-Datasets-v1.3/PROGRESS_REPORT.md` (distinguishing `readiness_verification`, `original_image_ingestion`, `foreground_extraction`, and `final_dataset_verification` without writing `supervisor_state.json`, `state.sqlite`, `build_progress.json`, or `SUPERVISOR_STOP`).
  - Completed R4 `/learn` assessment across `agy-customizations`, `~/.gemini/config/config.json`, `AGENTS.md`, and `docs/AGENT_WORKFLOW.md`: concluded **no `learning_proposal.md` is needed** (zero Antigravity configuration files modified).
  - Updated `docs/PROJECT_STATUS.md` and `docs/CHANGELOG.md`.
- **Files created or modified** Repository files: `docs/storage/regression_v13.json` (updated by Step 2 `scripts/regression.py --config D:/osr_v13.yaml`), `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md`. External artifacts (outside Git): `D:/OSR-Datasets-v1.3/PROGRESS_REPORT.md`, refreshed `D:/OSR-Datasets-v1.3/smoke-v1.3/` (`passed.json`), refreshed `D:/OSR-Datasets-v1.3-analysis/qc_sample/` (`qc_quantitative_summary.json` + `9` contact sheets), and refreshed `D:/OSR-Datasets-v1.3-analysis/resource_recalc_v13.json`. Zero modifications to `src/`, `scripts/`, `tests/`, `configs/`, `D:/osr_v13.yaml`, or `~/.gemini/` / `.agents/`.
- **Commands executed**
  - Baseline & hygiene checks: `git rev-parse --show-toplevel`, `git remote -v`, `git fetch origin`, `git status -uall`, `Get-ScheduledTask -TaskName 'OSR-ImageNet-Build-v13-Supervisor'`, `Get-CimInstance Win32_Process -Filter "Name LIKE '%python%'"`, `Get-PSDrive D`, `Get-Item 'D:/OSR-Datasets/downloads/writer.lock', 'D:/OSR-Datasets-v1.3/smoke-v1.3/writer.lock'`, `git diff --check`.
  - Full unit suite: `$env:PYTHONPATH = 'src;tests;.cache\siglip2-deps;.cache\siglip2-transitive'; & '..\test research\.venv\Scripts\python.exe' -B -m unittest discover -s tests -v`.
  - Ordered R3 Steps 1–8 + Supervisor verify (`$env:PYTHONPATH = 'src'`, `-B`): `src/build.py --config D:/osr_v13.yaml --smoke`, `scripts/regression.py --config D:/osr_v13.yaml`, `scripts/check_ablation.py D:/OSR-Datasets-v1.3/smoke-v1.3`, `src/build.py --config D:/osr_v13.yaml --estimate-storage`, `scripts/verify_constructed_datasets.py --config D:/osr_v13.yaml --smoke --full-pixel-check`, `scripts/verify_resnet50_smoke_v13.py`, `scripts/qc_sample_v13.py`, `scripts/benchmark_v13.py`, and `scripts/build_supervisor.py verify --config D:/osr_v13.yaml --no-scheduler --json`.
- **Actual measured results**
  - **R1 Profiling & Output-Identity Analysis (prior `284.23h` baseline run with `dinov2_features_s = 171.5978s`)**: `86/147` (`58.5%`) boxes were single-component (`n == 2`) while `61/147` (`41.5%`) multi-component boxes (`n > 2`) held `1,928` total components (`p50=1`, `p75=4`, `p90=24.4`, `max=631`, `105` ViT-g/14 forward batches). Sub-stage breakdown of `171.7001s` profiled `dinov2_features_s`: `models.net.forward_features(x)` (CUDA) `156.735s` (`91.3%`, ~`81.3 ms/component`), `prepare()` CPU crop/resize/patch-weight `10.6025s` (`6.2%`), `np.stack` + H2D `4.0989s` (`2.4%`), pooling/L2/D2H `0.2637s` (`0.15%`). `forward_features(x)` alone projects **`199.20` GPU hours** across `672,578` boxes (`+ 21.02` GPU hours HQ-SAM 2 = **`220.22` GPU hours** pure forward compute). Output-identity checks (`20` multi-component boxes / `186` components + `batch=32` check): `prepare_fast` bbox slicing is bit-exact (`np.array_equal == True`, `1.3509s -> 0.9816s`, `~2.9s / 147` boxes = `~3.7` GPU hours projected; unapplied to preserve frozen `src/*.py`), whereas cross-box batching with `autocast("cuda", bfloat16)` (`max_abs_diff = 3.66e-4`), `models.net.to(torch.bfloat16)` (`max_abs_diff = 5.51e-3`), and `channels_last` are **not output-identical**.
  - **Full `unittest discover -s tests -v`**: **`202/202` PASS** (`Ran 202 tests in 387.558s`, wall `404.241s`, `exit 0`, `0` failures, `0` errors, `0` skips).
  - **R3 Step 1 (`--smoke`)**: `exit 0` (`18.670s`), `run_smoke_0e741ed4226c`, `5` eligible / `7` extracted (`PASS=3`, `FLAGGED_FOR_REVIEW=4`, `radius_1=3`, `radius_2=4`), `2,480,935` B (`passed.json` at `2026-12-18T11:47:58Z`), seed `42`.
  - **R3 Step 2 (`regression.py`)**: `exit 0` (`45.349s`), `matched: 7` vs `D:/OSR-Datasets-v1.2/smoke-v1.2`, `commit: 27c6175b092c1bd60cc3a51738467557a0db7722`, `diagnostics_checked: 1`, `v13_bytes: 2,472,737` vs `v12_bytes: 2,568,078` (`3.71%` byte savings; `44.3%` square-padding pixel savings; `50.89%` vs `v11_bytes: 5,034,939`).
  - **R3 Step 3 (`check_ablation.py`)**: `exit 0` (`3.557s`), verified `7` instances from `5` sources (`schema_version: 1.3.0`).
  - **R3 Step 4 (`--estimate-storage`)**: `exit 0` (`2.981s`), `available_disk_bytes: 831,654,420,480`, `steady_state_permanent_bytes: 135,968,282,020` (`~135.97 GB`), `peak_simultaneous_disk_bytes: 170,821,839,564` (`~170.82 GB`), `fits_on_destination: true`.
  - **R3 Step 5 (`verify_constructed_datasets.py --smoke --full-pixel-check`)**: `exit 0` (`2.952s`), `SMOKE_VERIFIED`, `passed: true`, `7` instances (`train=0`, `validation=7`), `0` errors, `total_dataset_bytes: 2,472,737`.
  - **R3 Step 6 (`verify_resnet50_smoke_v13.py`)**: `exit 0` (`12.900s`), `legacy_square_parity_passed: true`, `all_e3_e4_e5_parity_passed: true`, `56` matched augmentation cases (`E1`–`E5`, `original` + `foreground`, `8` epochs), `passed: true`.
  - **R3 Step 7 (`qc_sample_v13.py`)**: `exit 0` (`438.653s`), `qc_quantitative_summary.json` (`2026-12-18T11:56:28Z`), `stage_a_pool: 200` (`100` val + `100` train, `198` unique sources, `170` WNIDs, `mean_pred_iou: 0.907373`, `mean_tight_rect_occupancy: 0.624870`), `stage_b_selected: 84` (`41` val + `43` train, `84` unique sources, `76` WNIDs, `17` observed strata, `FLAGGED_FOR_REVIEW: 51`, `PASS: 33`, `mean_pred_iou: 0.915923`, `mean_tight_rect_occupancy: 0.653634`), `9` contact sheets (`D:/OSR-Datasets-v1.3-analysis/qc_sample/visuals/`), `auto_excluded_count: 0`, **`manual_review_performed: false`**.
  - **R3 Step 8 (`benchmark_v13.py` -> `D:/OSR-Datasets-v1.3-analysis/resource_recalc_v13.json` at `2026-12-18T12:02:18Z`)**: **`exit 1` (HARD HALT)** (`345.968s`), `128` sources (`116` train + `12` val), `147` nonempty boxes, `NVIDIA RTX 4000 Ada Generation` (`8,119.67 MB` peak allocated / `9,576.0 MB` peak reserved), `dinov2_features_s: 179.8528s` (`228.58` GPU hours projected), `hq_sam2_encode_s: 15.2216s` (`18.93h`) + `hq_sam2_predict_s: 5.3264s` (`6.77h`) = `25.70` GPU hours (`254.28h` combined model-forward hours), `filter_mask_total_s: 187.0101s`, `extract_total_s: 212.7644s`, `projected_construction_seconds: 1,140,425.1`, **`projected_construction_gpu_hours: 316.78`** (`max_allowed_gpu_hours: 125.0`, `gpu_hours_within_budget: false`, `gate_passed: false`); disk storage & reserve **PASS** (`steady_state_permanent_bytes: 159,910,375,191`, `peak_simultaneous_disk_bytes: 199,689,385,237`, `remaining_free_after_peak_bytes: 631,926,422,251` >= `107,374,182,400` B / `100 GiB`, `free_reserve_ok: true`, `fits_on_destination: true`).
  - **R3 Step 9 (`build_supervisor.py verify --config D:/osr_v13.yaml --no-scheduler --json`)**: `exit 0` (`3.436s`), `passed: true`, `expected_run_id: run_prod_adb71e26a065`, `remaining_reserve_bytes: 660,829,893,940`, `writer_lock_held: false`, `scheduled_task.registered: false`, `issues: []`.
  - **Runtime / disk / locks**: `0` active Python processes (`Win32_Process`), `D:` `831,651,733,504` B (`~774.54 GiB`) free (`168,534,577,152` B used), `D:/OSR-Datasets/downloads/writer.lock` and `D:/OSR-Datasets-v1.3/smoke-v1.3/writer.lock` both `0` B and FREE, `OSR-ImageNet-Build-v13-Supervisor` NOT registered or started, `D:/OSR-Datasets-v1.3/` contains only `smoke-v1.3/` and `PROGRESS_REPORT.md`.
- **Software verification status** All `202/202` unit/integration tests, R3 Steps 1–7, and `build_supervisor.py verify` **PASSED** with zero fallback, synthetic, or partial metrics. R3 Step 8 (`benchmark_v13.py`) **FAILED** the `<= 125.0` GPU-hour resource budget gate (`316.78` GPU hours projected) and enforces an unbypassed halt on production extraction.
- **Known errors and limitations**
  - **R3.8 Mathematical GPU-Hour Floor**: Under frozen `C2 + D_adapt`, `models.net.forward_features(x)` (DINOv2 ViT-g/14 on RTX 4000 Ada) alone projects `199.20` GPU hours across `672,578` boxes (`+ 21.02h` HQ-SAM 2 = `220.22h` pure forward compute in R1 profiling; `316.78h` total in fresh Step 8 rerun). No strictly output-identical optimization can meet `<= 125.0` GPU hours on current hardware without either relaxing/waiving the budget cap or revising the frozen methodology.
  - **Manual QC Hold**: `manual_review_performed: false` across the `84` selected QC instances (`9` contact sheets).
  - **R4 `/learn` Conclusion**: Inspected `agy-customizations`, `~/.gemini/config/config.json`, `AGENTS.md`, and `docs/AGENT_WORKFLOW.md`; no `learning_proposal.md` is needed and zero Antigravity configuration files were modified.
- **Pending implementation tasks** Hold all production construction (`original_image_ingestion`, `foreground_extraction`, `final_dataset_verification`, `OSR-ImageNet-Build-v13-Supervisor`) until researcher decisions resolve R3.8 and manual QC review; after authorized full extraction completes in a future phase, run post-build `verify_constructed_datasets.py --full-pixel-check`, `analyze_geometry.py`, known-training cohort finalization, final bucket fitting (`final_buckets_fitted: false`), class-noise atlas publication (`class_noise_atlases_published: false`), and downstream training/evaluation.
- **Research decisions requiring approval** (1) Resolve R3.8 (`316.78` projected GPU hours / `199.20h` DINOv2 CUDA floor vs `<= 125.0` cap): either authorize the full RTX 4000 Ada compute budget or approve a versioned algorithmic/methodology revision (`IMPLEMENTATION_RECORD.md` update + full R3 re-verification); (2) Complete manual visual review of the `9` QC contact sheets (`D:/OSR-Datasets-v1.3-analysis/qc_sample/visuals/`); (3) Remaining experimental/cohort approvals (`E5` noise/resampling/exposure/bucketing parameters and OSR known/unknown WNID split).
- **Paths to supporting files** External 4-phase report `D:/OSR-Datasets-v1.3/PROGRESS_REPORT.md`, `D:/osr_v13.yaml`, `D:/OSR-Datasets-v1.3/smoke-v1.3/passed.json`, `D:/OSR-Datasets-v1.3-analysis/qc_sample/qc_quantitative_summary.json`, `D:/OSR-Datasets-v1.3-analysis/resource_recalc_v13.json`, [v1.3 smoke regression](storage/regression_v13.json), [Implementation record](IMPLEMENTATION_RECORD.md), [Dataset card](DATASET_CARD.md), [Recovery audit](RECOVERY_AUDIT.md), [Build supervisor runbook](BUILD_SUPERVISOR.md).
- **Relevant Git commit identifiers** Base `HEAD == origin/main == 27c6175b092c1bd60cc3a51738467557a0db7722`; R1–R4 v1.3 profiling proof, R3.8 re-verification halt, external progress report, and `/learn` documentation checkpoint follows `27c6175b092c1bd60cc3a51738467557a0db7722`.

## v1.3 readiness verification, build supervisor, and R3 resource-budget gate halt (2026-12-17)

- **Last updated** 2026-12-17 UTC (`2026-12-17T17:52:30Z`).
- **Current research phase** **COMPLETE** for v1.3 software, `semantic_analysis.py` feature-contract parity, independent Task Scheduler build supervisor, schema `1.3.0` (`native_tight_rect_v1`) compatibility, smoke/legacy-square parity, and stratified QC gates; **PRODUCTION LAUNCH GATED / HALTED AT R3.8** (`scripts/benchmark_v13.py` projected `284.23` GPU hours > `125.0` GPU-hour threshold; `OSR-ImageNet-Build-v13-Supervisor` NOT registered or started; zero duplicate processes; zero recognition-model training started).
- **Approved tasks** Verify and integrate M1 (`convnextv2`/`siglip2` `bind_export` evaluation metadata parity and `1.2.0`/`1.3.0` schema compatibility), M2 (`scripts/build_supervisor.py`, `scripts/install_build_supervisor.ps1`, `docs/BUILD_SUPERVISOR.md`, `tests/test_build_supervisor.py`), and M3 (`scripts/verify_resnet50_smoke_v13.py` with read-only `smoke-v1.2` unpadded RGB/mask & `DynamicDataset` `E4`/`foreground` tensor parity, `scripts/qc_sample_v13.py`, `scripts/benchmark_v13.py`, and full `unittest discover -s tests -v`), enforce the R3 resource-budget launch gate, and update authoritative documentation.
- **Completed implementation**
  - Verified M1 `bind_export(provenance, model)` evaluation feature-contract parity in `src/convnextv2/cli.py` and `src/siglip2/cli.py`, plus `1.2.0`/`1.3.0` compatibility across `src/resnet50/data.py`, `src/standard_vit/{study,semantic}.py`, and `scripts/validate_training_data.py` (including fail-closed rejection of non-null square-padding fields under `1.3.0`).
  - Verified M2 persistent independent Windows Task Scheduler supervisor (`scripts/build_supervisor.py`, `scripts/install_build_supervisor.ps1`, `docs/BUILD_SUPERVISOR.md`, `tests/test_build_supervisor.py`) with `supervisor.lock`, non-destructive `writer.lock` adoption, `STOP_EXIT_CODE = 75`, `SUPERVISOR_STOP` / transient OS-signal `STOP` cleanup, bounded `15s`–`300s` retry/backoff, `1800s` exempted stall detection, bounded `?mode=ro` SQLite polling, and post-extraction `verify_constructed_datasets.py` + `analyze_geometry.py` (`final_buckets_fitted: false`, `class_noise_atlases_published: false`) automation.
  - Added read-only `D:/OSR-Datasets-v1.2/smoke-v1.2` unpadded RGB/mask and `DynamicDataset` `"E4"`/`"foreground"` tensor parity checks to `scripts/verify_resnet50_smoke_v13.py`.
  - Fixed `sys.path` ordering (`src/` before `scripts/`) in `tests/test_build_supervisor.py` and `tests/test_download_supervisor.py` so `scripts/{convnextv2,dinov3}.py` no longer shadow `src/{convnextv2,dinov3}/` during `unittest discover`.
  - Updated `docs/IMPLEMENTATION_RECORD.md` (`1.11` / Section 07 active schema `1.3.0`), `docs/DATASET_CARD.md`, `docs/RECOVERY_AUDIT.md`, `docs/PROJECT_STATUS.md`, and `docs/CHANGELOG.md`.
- **Files created or modified** Recovered and verified working tree (`34` modified tracked files + `9` untracked files, plus the `5` updated docs): `configs/{METADATA_SCHEMA.json,production.yaml}`, `src/{ablation,build,capacity,instance,reports,storage}.py`, `src/experiments/{geometry,resampling}.py`, `src/convnextv2/{cli,data}.py`, `src/dinov3/data.py`, `src/resnet50/data.py`, `src/siglip2/cli.py`, `src/standard_vit/{semantic,study}.py`, `scripts/{analyze_geometry,check_ablation,measure_storage,regression,verify_constructed_datasets}.py`, `scripts/{benchmark_v13,build_supervisor,qc_sample_v13,verify_resnet50_smoke_v13}.py`, `scripts/install_build_supervisor.ps1`, `tests/test_{ablation,build_supervisor,convnextv2,dinov3,download_supervisor,experiments_e1_e5,geometry_and_bucketing,pipeline,production_approval,resnet50_dynamic,siglip2,standard_vit,v13_recovery,verify_constructed_datasets}.py`, `docs/storage/regression_v13.json`, `docs/{BUILD_SUPERVISOR,IMPLEMENTATION_RECORD,DATASET_CARD,RECOVERY_AUDIT,PROJECT_STATUS,CHANGELOG}.md`.
- **Commands executed**
  - `$env:PYTHONPATH = 'src;tests;.cache\siglip2-deps;.cache\siglip2-transitive'; & '..\test research\.venv\Scripts\python.exe' -B -m unittest discover -s tests -v`
  - Isolated Gate 2 verification runs (`Shard A`: `104/104`; `Shard B`: `25/25`; Challenger `21/21` + adversarial tamper/lock/budget probes) and PowerShell AST check (`[System.Management.Automation.Language.Parser]::ParseFile('scripts/install_build_supervisor.ps1', ...)`)
  - Ordered R3 Steps 1–8 (`PYTHONPATH='src'`, `-B`): `src/build.py --config D:/osr_v13.yaml --smoke`, `scripts/regression.py --config D:/osr_v13.yaml`, `scripts/check_ablation.py D:/OSR-Datasets-v1.3/smoke-v1.3`, `src/build.py --config D:/osr_v13.yaml --estimate-storage`, `scripts/verify_constructed_datasets.py --config D:/osr_v13.yaml --smoke --full-pixel-check`, `scripts/verify_resnet50_smoke_v13.py`, `scripts/qc_sample_v13.py`, `scripts/benchmark_v13.py`
  - `git diff --check`, `git status -uall`, `Win32_Process`, `Get-PSDrive D`, and `writer.lock` checks
- **Actual measured results**
  - **Full `unittest discover -s tests -v` (21 test modules)**: **`202/202` PASS** (`Ran 202 tests in 321.271s`, wall `331.891s`, `exit 0`, `0` failures, `0` errors, `0` skips); Gate 2 Shard A (`104/104`), Shard B (`25/25`, PowerShell AST `0` syntax errors), and Challenger (`21/21` + adversarial tamper/lock/budget probes) all PASS.
  - **R3 Step 1 (`--smoke`)**: `exit 0` (`46.683s` wall / `30.766s` build), `run_smoke_0e741ed4226c`, `5` eligible sources / `7` extracted instances (`PASS=3`, `FLAGGED_FOR_REVIEW=4`, `radius_1=3`, `radius_2=4`), `2,556,877` B, schema `1.3.0`, seed `42`.
  - **R3 Step 2 (`regression.py`)**: `exit 0` (`48.525s`), `7/7` matched against `D:/OSR-Datasets-v1.2/smoke-v1.2`, `1` diagnostic checked (`ILSVRC2012_val_00000293__box_00`), `v13_bytes: 2,472,734` vs `v12_bytes: 2,568,078` (`3.71%` byte savings; `44.3%` square-padding pixel savings; `50.89%` vs `v1.1`).
  - **R3 Step 3 (`check_ablation.py`)**: `exit 0` (`5.991s`), verified `7` instances from `5` sources (schema `1.3.0`).
  - **R3 Step 4 (`--estimate-storage`)**: `exit 0` (`5.485s`), `135.97 GB` steady / `170.82 GB` streaming peak (`660,835,874,097` B remaining >= `100 GiB`, `fits_on_destination: true`).
  - **R3 Step 5 (`verify_constructed_datasets.py --smoke --full-pixel-check`)**: `exit 0` (`5.163s`), `SMOKE_VERIFIED`, `passed: true`, `7` instances, `0` integrity/mask/bounds/fk errors.
  - **R3 Step 6 (`verify_resnet50_smoke_v13.py`)**: `exit 0` (`17.203s`), `legacy_square_parity_passed: true`, `all_e3_e4_e5_parity_passed: true`, `56` matched cases across 8 epochs (`E1`–`E5` + `original`/`foreground`), `passed: true`.
  - **R3 Step 7 (`qc_sample_v13.py`)**: `exit 0` (`435.268s` wall / `429.77s` runtime), `stage_a_pool_size: 200` (`100` train + `100` val, `198` unique sources, `170` WNIDs), `stage_b_selected_count: 84` (`43` train + `41` val, `84` unique sources, `76` WNIDs) across 17 observed strata, `9` contact sheets, `auto_excluded_count: 0`, `manual_review_performed: false`, `mean_pred_iou: 0.9159`, `mean_tight_rect_occupancy: 0.6536`, `FLAGGED_FOR_REVIEW: 51`, `PASS: 33`.
  - **R3 Step 8 (`benchmark_v13.py`)**: **`exit 1` (FAIL — Budget Gate)** (`317.200s` wall), `128` real sources (`116` train + `12` val) / `147` nonempty boxes on `NVIDIA RTX 4000 Ada Generation` (`8,119.67 MB` peak allocated / `9,576.0 MB` peak reserved), `dinov2_features_s = 171.5978s` (`filter_mask_total_s = 176.1387s`, `extract_total_s = 195.2096s`), projecting `1,023,233.2s` = **`284.23` GPU hours > `125.0` `max_allowed_gpu_hours`** (`gpu_hours_within_budget: false`, `gate_passed: false`); storage reserve PASS (`159.91 GB` steady / `199.69 GB` peak, `remaining_free_after_peak_bytes = 631,929,726,807` [`~631.93 GB`] >= `100 GiB`, `free_reserve_ok: true`, `fits_on_destination: true`).
  - **Runtime / disk / locks**: `0` active Python processes (`Win32_Process`), `D:` `774.54 GiB` (`~831.66 GB` / `831,657,717,760` B) free (`774.54 GB` reported at completion), `D:/OSR-Datasets/downloads/writer.lock` and `D:/OSR-Datasets-v1.3/smoke-v1.3/writer.lock` both `0` B and FREE, `OSR-ImageNet-Build-v13-Supervisor` NOT registered or started.
- **Software verification status** All software unit/integration tests (`202/202`), PowerShell AST syntax (`0` errors), schema/feature-contract/adversarial checks, and R3 readiness/smoke/legacy-parity/QC steps (Steps 1–7) **PASSED** with zero fallback, synthetic, or partial metrics. R3 Step 8 (`benchmark_v13.py`) **FAILED** the `125.0` GPU-hour budget gate (`284.23` GPU hours projected).
- **Known errors and limitations** Production construction (`573,036` eligible sources / `672,578` eligible boxes) is blocked at R3.8 by the measured `284.23` GPU-hour projection (driven by per-component DINOv2 ViT-g/14 inference at `171.5978s` per `147` boxes), exceeding the `125.0` GPU-hour threshold. Non-blocking observation: `build_supervisor.py` treats a transient `> 1.0s` SQLite read lock (`?mode=ro`, `timeout=1.0`) as `0` counts for one poll cycle without affecting `1800s` stall detection. Manual visual review of the `9` QC contact sheets has not yet been performed (`manual_review_performed: false`).
- **Pending implementation tasks** Await researcher decision on the R3.8 GPU-hour gate before any production launch (`OSR-ImageNet-Build-v13-Supervisor`); after full extraction completes in a later authorized phase, run post-build verification (`verify_constructed_datasets.py`), geometry analysis (`analyze_geometry.py`), known-training cohort finalization, final bucket fitting (`final_buckets_fitted: false`), class-noise atlas publication (`class_noise_atlases_published: false`), and downstream training/evaluation.
- **Research decisions requiring approval** (1) Authorize either the measured `~284.2` GPU-hour (~11.8 days on RTX 4000 Ada) production build budget OR a researcher-approved algorithmic/DINOv2 optimization/methodology revision (noting any `src/*.py` edit requires re-running R3 gates from `--smoke`); (2) Complete manual review of the `9` QC contact sheets (`D:/OSR-Datasets-v1.3-analysis/qc_sample/visuals/`); (3) Remaining experimental/cohort approvals (`E5` noise/resampling/exposure/bucketing parameters and OSR known/unknown WNID split).
- **Paths to supporting files** [Implementation record](IMPLEMENTATION_RECORD.md), [Dataset card](DATASET_CARD.md), [Recovery audit](RECOVERY_AUDIT.md), [Build supervisor runbook](BUILD_SUPERVISOR.md), [v1.3 smoke regression](storage/regression_v13.json), external `D:/osr_v13.yaml`, `D:/OSR-Datasets-v1.3/smoke-v1.3/passed.json`, `D:/OSR-Datasets-v1.3-analysis/qc_sample/qc_quantitative_summary.json`, `D:/OSR-Datasets-v1.3-analysis/resource_recalc_v13.json`.
- **Relevant Git commit identifiers** Base `HEAD == origin/main == 76dff1bc733c09f77fe26af124ea98e2930a8109`; v1.3 recovery, R1–R3 verification, and R3.8 gated-halt documentation checkpoint follows `76dff1bc733c09f77fe26af124ea98e2930a8109`.

## Dynamic ResNet-50 implementation and verification (2026-12-17)

- **Last updated** 2026-12-17 IST.
- **Current research phase** Dynamic E1–E5 preprocessing engineering and read-only compatibility checks.
- **Approved tasks** Preserve legacy artifacts, integrate the native reader and five versioned conditions, implement bucket fitting and atlas publication safeguards, and verify the ResNet-50 path with historical data and isolated engineering fixtures.
- **Completed implementation** Added centered noise assets, matched photometry, native/legacy reading, class/source-weighted direct bucketing, epoch-seeded homogeneous plans with explicit tails, versioned training and common label-independent evaluation and feature export. Fixed inconsistent evaluation-export provenance in the existing semantic integration.
- **Files changed** Experiment utilities, the ResNet-50 driver/data/trainer, shared optional mask and optimizer hooks, OSR feature readers, two analysis and verification scripts, focused tests and the linked runbooks.
- **Commands executed** `scripts/analyze_resnet50_buckets.py explore`, `scripts/verify_resnet50_dynamic.py`, focused unit suites, CLI validation, historical `scripts/regression.py --read-only`, and Git hygiene checks.
- **Actual measured results** Nine aligned shapes were feasible. The historical eight-shape candidate yielded 7.14% family/class/source-weighted padding and 8.91% mean XML-box padding. All seven smoke foregrounds matched across E3–E5 for 56 augmentation cases before and after normalization. The historical 9.3235 boundary MAE and zero background bleed were reproduced. Two reproducibility passes over 1,000 in-memory atlas patterns had zero collisions. CUDA forwards retained 2,048-dimensional features across the candidate shapes.
- **Software verification status** 41/41 scoped tests passed in 32.192 s, including legacy semantic feature exports, the dynamic E5 feature export, and exact epoch resume. Read-only historical regression matched seven instances and one diagnostic. Inputs preflight passed. The download writer lock was free.
- **Known errors and limitations** The production data receipt still binds the published legacy Arrow schema. Actual native foreground statistics, storage verification and a production training resource measurement require the separate native construction task. The existing smoke subset contains zero thin/small cases under the audit thresholds.
- **Pending implementation tasks** Deliver the separately versioned native writer and schema-backed receipt, verify the full corpus, fit on the approved known-training roster, and publish the atlas assets in an external storage location. Verify the actual pilot resource budget and obtain launch approvals.
- **Research decisions requiring approval** Known/unknown partition and cohort, on-cohort bucket selection, and production budget and launch.
- **Supporting paths** [Dynamic verification](RESNET50_DYNAMIC_PREPROCESSING.md), [ResNet-50 runbook](models/RESNET50.md), and external reports `D:/OSR-Datasets-v1.2-analysis/resnet50_dynamic_v2_bucket_analysis.json` and `resnet50_dynamic_v2_verification.json`.
- **Git provenance** Research approval recorded in `aacc77881bd7459ee0893cf1d932fd3450f47338`. Implementation checkpoint subject “Integrate and verify dynamic ResNet-50 preprocessing v2”.

## Dynamic ResNet-50 revision authorized (2026-12-17)

- **Last updated** 2026-12-17 IST.
- **Current research phase** Dynamic preprocessing and classifier integration.
- **Approved tasks** Implement five ResNet-50 conditions and compatibility verification for native and legacy foregrounds.
- **Completed implementation** Recorded approved storage, training, evaluation, augmentation and noise decisions.
- **Files changed** Implementation record, experiment plan, dataset card, project status and changelog.
- **Commands executed** Git fetch, process and disk inspection, geometry and implementation review, and whitespace check.
- **Measured results** Local and remote started at `0f02308`. Drive D had 831,666,724,864 bytes free. Only smoke constructions were present in the versioned dataset root.
- **Verification status** Approval and documentation checkpoint. Engineering verification follows.
- **Known limitations** Native artifacts and the approved production cohort are pending.
- **Pending implementation** Dynamic transforms, ResNet-50 integration, measurements and verification.
- **Research decisions requiring approval** Final partition, cohort, bucket selection and resource budget.
- **Supporting paths** [Experiment plan](EXPERIMENT_PLAN.md), [dataset card](DATASET_CARD.md), and [geometry report](PHASE3_GEOMETRY_AND_COMPATIBILITY.md).
- **Git provenance** Baseline geometry commits `b3c8722` and `0f02308`.

## Phase 3 readiness gates, E1-E5 preprocessing & noise framework, geometry analysis, and bucketing investigation (2026-12-17)

- **Last updated** 2026-12-17 IST.
- **Current research phase** Pre-construction Phase 3 readiness gates, `E1`–`E5` fixed class-specific noise & diagnostic framework, 1,000-class real-data geometry statistics, scalable Method A/B/C bucketing exploration, and 6-architecture compatibility matrix **COMPLETE** (`src/experiments/` verified). Full GPU production construction of `ImageNet-BBox` and `ImageNet-Instance-Foreground` (`~100–104h`, `135.97 GB` steady / `170.82 GB` streaming peak) remains **GATED ON RESEARCHER APPROVAL AND INDEPENDENT-TERMINAL EXECUTION**; downstream model training and OSR evaluation remain **NOT STARTED**.
- **Approved tasks** Re-verify the completed acquisition milestone (`35805ce`), runtime checkpoints/VRAM, and versioned production readiness gates (`--smoke`, `regression.py`, `--estimate-storage`) while preserving historical `D:/OSR-Datasets/smoke*` baselines; update `E5` in `docs/EXPERIMENT_PLAN.md` to fixed class-specific synthetic noise with strict train/eval leakage safeguards and 8 inference diagnostics + oracle separation; implement tight-rectangle recovery, mask-aware vs standard resampling audits, matched source-to-instance exposure analysis, real-data 1,000-class source/XML-box geometry statistics, scalable Method A/B/C bucketing comparison without unapproved split fitting, `BucketBatchSampler`, and a code-verified 6-architecture compatibility matrix.
- **Completed implementation**
  - Created isolated versioned config `D:/osr_v12.yaml` (`destination: D:/OSR-Datasets-v1.2`), preserved historical `D:/OSR-Datasets/smoke*` and `D:/osr.yaml`, passed fresh `src/build.py --config D:/osr_v12.yaml --smoke`, `scripts/regression.py --config D:/osr_v12.yaml`, `scripts/check_ablation.py`, `src/build.py --config D:/osr_v12.yaml --estimate-storage`, and isolated resumability/signature-mismatch checks (keeping top-level `src/*.py` untouched so smoke/production signatures stay valid).
  - Implemented `src/experiments/` (`__init__.py` importing `sampler`/`torch` first on Windows to prevent `c10.dll` `WinError 1114`, `noise.py`, `resampling.py`, `conditions.py`, `diagnostics.py`, `exposure.py`, `geometry.py`, `bucketing.py`, `sampler.py`, `compatibility.py`), `scripts/analyze_geometry.py`, `scripts/verify_constructed_datasets.py`, `tests/test_experiments_e1_e5.py`, `tests/test_geometry_and_bucketing.py`, and `tests/test_verify_constructed_datasets.py`.
  - Updated `docs/EXPERIMENT_PLAN.md`, `docs/DATASET_CARD.md`, `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md`, and created `docs/PHASE3_GEOMETRY_AND_COMPATIBILITY.md`.
- **Files created or modified** Repository files: `src/experiments/{__init__,noise,resampling,conditions,diagnostics,exposure,geometry,bucketing,sampler,compatibility}.py`, `scripts/{analyze_geometry,verify_constructed_datasets}.py`, `tests/{test_experiments_e1_e5,test_geometry_and_bucketing,test_verify_constructed_datasets}.py`, `docs/storage/regression.json`, `docs/{EXPERIMENT_PLAN,DATASET_CARD,PROJECT_STATUS,CHANGELOG,PHASE3_GEOMETRY_AND_COMPATIBILITY}.md`. External artifacts (kept outside Git): `D:/osr_v12.yaml`, `D:/OSR-Datasets-v1.2/smoke-v1.{1,2}/`, `D:/OSR-Datasets-v1.2-analysis/` (CSV/Zstd Parquet/JSON/PNGs, including `class_noise_manifest_v1.json` and `exposure_cohort_comparison.json`).
- **Commands executed** Verified Git sync at `35805ce1df2926dc0729b082b33c49f0cde6b711`, Python `3.12.10` (`pip check`, PyTorch `2.10.0+cu128`, CUDA `12.8`, RTX 4000 Ada `21.47 GB` total / `20.18 GB` free), `sam-hq` / `sam-hq2` commit `e696978d60352dc9a26b12631cd91781502c6546`, checkpoint SHA-256s (`sam2.1_hq_hiera_large.pt`, `vit_giant_patch14_dinov2.safetensors`, SigLIP 2 offline snapshot `75de2d55...`); ran `--smoke`, `regression.py`, `check_ablation.py`, `--estimate-storage`, isolated temp resumability tests, `scripts/analyze_geometry.py`, `scripts/verify_constructed_datasets.py --smoke --full-pixel-check`, `unittest` suites across experiments/geometry/verifier/pipeline/acquisition/Hiera/DINOv3/approval, and `git diff --check`.
- **Actual measured results**
  - **Readiness gates (`D:/osr_v12.yaml`)**: `--smoke` exit `0` (`39.78s`, `8,430 MB` peak VRAM, `7` instances from `5` sources: `PASS=3`, `FLAGGED_FOR_REVIEW=4`, `radius_1=3`, `radius_2=4`); `regression.py` exit `0` (`36.79s`, `7` matched, `1` diagnostic replay, `run_id: run_smoke_0f6ea8ecd812`, `2,568,078` vs `5,034,939` B, `48.99%` savings); `verify_constructed_datasets.py --smoke --full-pixel-check` exit `0` (`2,568,078` B exact match, `0` integrity/centering/mask errors); `check_ablation.py` exit `0`; `--estimate-storage` exit `0` (`831.70 GB` free at gate check / `831.67 GB` final free on `D:`, `135.97 GB` steady permanent estimate, `170.82 GB` streaming `low_localized` peak, `fits_on_destination: true` across all 4 scenarios). Throughput micro-benchmark on 5 smoke images / 7 boxes (`24.99s` cold model load + `3.72s` steady extract, `0.1633s/img + 0.4110s/box`) projects **`~100–104` GPU hours** (~4.3 days) for `573,036` eligible sources / `672,578` boxes (plus ~1h full audit).
  - **E5 noise, resampling & full cohort exposure**: `ClassNoiseGenerator` verified `0` seed collisions & `0` pattern collisions across all `1,000` devkit `meta.mat` WNIDs at `(224, 224)` (`D:/OSR-Datasets-v1.2-analysis/class_noise_manifest_v1.json`), exact cross-process determinism under varying `PYTHONHASHSEED`, and interpolation-free coordinate overlap across sizes. Full 7-instance `audit_resampling` on `smoke-v1.2` (`smoke_v1_2_resampling_audit.json`) measured mean `boundary_bg_bleed_mae`: `16.35` (`standard_rgb_interp`), `9.81` (`mask_interp`), `0.0` (`shared_foreground_resampling`), `0.0` (`mask_aware_foreground_resampling`, lowest foreground error `9.32` MAE, `all_e4_e5_foreground_equal=True`). Full-dataset exposure analysis (`exposure_cohort_comparison.json`) shows `48,860` (`9.34%`) multi-instance training sources (`1`–`17` boxes/source -> `15.30x` class imbalance under repeat vs `13.82x` at `1x` source weight under rotation) and `11,700` (`23.44%`) multi-instance validation sources (`1`–`20` boxes/source -> `5.50x` val imbalance under repeat vs `1.16x` under source-balanced sampling).
  - **Real geometry & bucketing (`155.86s` initial / `150.63s` cached, 5 figures)**: `train_sources` (`523,115`, AR mean `1.217`, square pad `26.84%`), `train_boxes` (`592,214`, AR mean `1.305`, `p5–p95 [0.42, 2.74]`, square pad `31.79%`, p95 `70.09%`), `val_sources` (`49,921`, pad `23.81%`), `val_boxes` (`80,364`, pad `32.63%`), `smoke-v1.2` tight foreground (`7`, mean tight-rect occupancy `56.73%` vs native square occupancy `30.68%`). Oracle class-mean dimensions reduce box padding by only `5.28` pp (`31.79% -> 26.51%`) while `28.91%` of boxes exceed `35%` padding and `12.23%` suffer `>2x` aspect mismatch; meanwhile observable `Method C` (`stride=16, tol=5%, K=8`) cuts source padding to **`2.45%`** (`0.43s`) and box padding to **`8.24%`** (`0.63s`, vs Method B `9.21%` at `1.04s`) with `99.98%` batch utilization and `31.09` unique classes/batch of 32 (`100%` mixed multi-sample batches). Exact `0.0` diff parity verified against `../test research/docs/bucket_fixture.json`.
  - **6-architecture audit**: `all_repo_references_verified=True` across all 6 families (`DINOv3`, `ConvNeXt V2 + FCMAE`, `ResNet-50` support rectangular inputs with caveats like `koleo_loss B>=2` and `ResNet-50` `BatchNorm2d` `B>=2` / `side>=33`; `Standard ViT-B/16`, `Hiera-Base`, `SigLIP 2 Base/16` are locked to `224x224` as implemented).
- **Software verification status** Post-integration unit suites (`test_verify_constructed_datasets.py` + `test_experiments_e1_e5.py` + `test_geometry_and_bucketing.py`, `test_ablation.py`, `test_readiness.py`, `test_pipeline.py`), `test_dinov3.py` (`5/5`), `test_hiera.py` (`7/7`), `test_production_approval.py` (`1/1`), `tests/test_{download,phase1_acceptance,phase2c_images,archives,download_supervisor}.py` (`60/60`), `scripts/verify_constructed_datasets.py --smoke --full-pixel-check`, `scripts/check_ablation.py`, and `scripts/regression.py --config D:/osr_v12.yaml --read-only` passed; `git diff --check` clean.
- **Known errors and limitations** Pre-existing out-of-scope errors persist in `tests/test_standard_vit.py` (`study.py:353`), `tests/test_resnet50.py` (`semantic_analysis.py:27`), `tests/test_convnextv2.py`, and `tests/test_siglip2.py` (untouched per scope). Full `ImageNet-BBox` and `ImageNet-Instance-Foreground` construction (~`100–104h`) is unexecuted pending explicit researcher authorization and independent-terminal launch; smoke throughput excludes nested `ILSVRC2012_img_train.tar` seek I/O. Unresolved `E5`/resampling/photometric/exposure/bucketing parameters remain marked `PENDING_RESEARCH_REVIEW`.
- **Pending implementation tasks** Obtain researcher review/approvals (below), launch `src/build.py --config D:/osr_v12.yaml` in an independent Windows PowerShell session (`D:/OSR-Datasets-v1.2/state.sqlite` resumable), run post-construction `scripts/verify_constructed_datasets.py --config D:/osr_v12.yaml --full-pixel-check` and real foreground geometry stats via `scripts/analyze_geometry.py --reuse-cached-parquet --foreground-parquet D:/OSR-Datasets-v1.2/ImageNet-Instance-Foreground/annotations/metadata.parquet`, fit frozen buckets only after OSR partition approval, and only then proceed toward Phase 4 training:
  ```powershell
  $py = '..\test research\.venv\Scripts\python.exe'
  $env:PYTHONPATH = 'src'
  New-Item -ItemType Directory -Force 'D:/OSR-Datasets-v1.2/logs' | Out-Null
  $tag = Get-Date -Format yyyyMMdd-HHmmss
  & $py -u src/build.py --config D:/osr_v12.yaml 1> "D:/OSR-Datasets-v1.2/logs/build_v12_$tag.out.log" 2> "D:/OSR-Datasets-v1.2/logs/build_v12_$tag.err.log"
  ```
- **Research decisions requiring approval** (1) Phase 3 GPU dataset build authorization & budget (`~100–104h`, `135.97 GB` steady / `170.82 GB` peak) via `D:/osr_v12.yaml`; (2) `E5` noise distribution (`symmetric_binary_0_255`), channel policy (`identical_rgb`), crop rule (`top_left` vs `centered_origin`), evaluation noise mode, and photometric jitter scope; (3) foreground resampling mode (`mask_aware_foreground_resampling` vs `shared_foreground_resampling`); (4) matched exposure policy (`repeat_per_instance` vs `source_balanced_rotation`); (5) rectangular bucketing adoption vs Control 7 fixed square + `Standard ViT` / `Hiera` / `SigLIP 2` scope; (6) OSR known/unknown WNID split and dog-breed exclusion retention.
- **Paths to supporting files** [Experiment plan](EXPERIMENT_PLAN.md), [geometry & compatibility report](PHASE3_GEOMETRY_AND_COMPATIBILITY.md), [dataset card](DATASET_CARD.md), [smoke regression](storage/regression.json), `D:/osr_v12.yaml`, `D:/OSR-Datasets-v1.2-analysis/geometry_analysis_summary.json`.
- **Relevant Git commit identifiers** Acquisition & audit completion commit `35805ce1df2926dc0729b082b33c49f0cde6b711`; Phase 3 readiness gates, `E1`–`E5` noise/diagnostics, geometry analysis, bucketing, and compatibility commit follows `35805ce1df2926dc0729b082b33c49f0cde6b711`.

## ImageNet-1K acquisition completion, full audit, and inventory finalization (2026-12-17)

- **Last updated** 2026-12-17 IST.
- **Current research phase** Canonical ImageNet-1K CLS-LOC inputs verified and finalized (`COMPLETE`); **INPUTS VERIFIED — READY FOR PRE-CONSTRUCTION REVIEW** (production dataset construction and downstream model training remain gated on pinned HQ-SAM 2 / DINOv2 runtime/weight verification, `D:/osr.yaml` smoke/regression checks, and explicit researcher approval).
- **Approved tasks** Verify the autonomous completion of `ILSVRC2012_img_train.tar`, inspect all post-download verification, full dataset audit, and `inventory_inputs.py --finalize` artifacts, reconcile per-class coverage, and publish the verified results to GitHub.
- **Completed implementation** Published full-archive verification results across all `1,000` training classes (`1,281,167` decoded images), reconciled `docs/storage/dataset_verification_class_coverage.csv` (all `1,000` rows populated, `0` blank entries), updated `docs/DATASET_VERIFICATION_REPORT.md`, `docs/DATASET_CARD.md`, `docs/DOWNLOADS.md`, `docs/DOWNLOAD_SUPERVISOR.md`, `docs/PROJECT_STATUS.md`, and `docs/CHANGELOG.md`, and verified `D:/osr.yaml` against `readiness.preflight()`.
- **Files created or modified** `docs/DATASET_VERIFICATION_REPORT.md`, `docs/storage/dataset_verification_class_coverage.csv`, `docs/DATASET_CARD.md`, `docs/DOWNLOADS.md`, `docs/DOWNLOAD_SUPERVISOR.md`, `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md` (external verified files preserved: `D:/osr.yaml`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_train.tar`, `D:/OSR-Datasets/inventory/verified.json`, `D:/OSR-Datasets/inventory/post_download_completion.json`, `D:/OSR-Datasets/inventory/dataset-audit/summary.json`; historical `D:/osr_phase1.yaml` and `D:/OSR-Datasets/smoke*` preserved untouched).
- **Commands executed** Inspected `git status -uall`, `git fetch origin`, `install_download_supervisor.ps1 -Action status`, `download_torrent.py status`, `download_imagenet.py status`, `download_manifest.json`, `supervisor_state.json`, `D:/OSR-Datasets/downloads/logs/{supervisor.log,post_download_audit.log,train_supervisor_20261216-100445.out.log}`, `D:/osr.yaml`, `D:/OSR-Datasets/inventory/{verified.json,post_download_completion.json,dataset-audit/summary.json}`; ran `download_supervisor.validate_full_audit_summary()`, `readiness.preflight()`, CSV/JSON reconciliation, acquisition/supervisor/pipeline unit suites, and `git diff --check`.
- **Actual measured results** Following `2026-12-16 09:59:59 IST` Windows logon auto-start (`OSR-ImageNet-Download-Supervisor`), `ILSVRC2012_img_train.tar` completed all `70,524/70,524` pieces (`147,897,477,120` B, `100.00%`, `85` manifest retries, `5` supervisor retries, `0` stalls), promoted to `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_train.tar` (`2026-12-16T18:56:45Z` / `2026-12-17 00:26:45 IST`), matched official MD5 `1d675b47d978889d74fa0da5fadfb00e`, and recorded SHA-256 `b08200a27a8e34218a0e58fde36b0fe8f73bc377f4acea2d91602057c3ca45bb`. Post-download `download_torrent.py verify` (`00:26:45–01:03:59 IST`), full `audit_imagenet.py` (`01:03:59–02:00:13 IST`, `3,365.6s` log / `3,364.97s` recorded audit runtime), `D:/osr.yaml` generation, and `inventory_inputs.py --config D:/osr.yaml --finalize` (`02:31:40 IST`) all passed (`supervisor_state.json` `status: "COMPLETE"`, `verified: true`, `audit_status: "complete"`, `inventory_status: "finalized"`, `production_approval_generated: false`). Audit totals: `1,000/1,000` readable train class tars (`732–1,300` images each), `1,281,167/1,281,167` decoded train images (`0` failures, `19` decoder warnings, `1` PNG in `.JPEG`), `50,000/50,000` decoded val images, `543,922` valid train XMLs (`624` `XML_ID_MISMATCH`, `21,439` dog-breed exclusions across `116` classes, `19,956` valid XMLs without target box, `0` orphans, `0` unverified joins), `523,115` train policy-eligible sources / `592,214` boxes (`959` EXIF-0 exclusions across `851` images; `91–1,258` sources and `92–1,408` boxes per class), and `49,921` val policy-eligible sources / `80,364` boxes (`113` EXIF-0 exclusions across `79` images) = `573,036` total policy-eligible sources and `672,578` boxes. `D:` has `831,706,365,952` bytes free; `writer.lock` is free with zero active Python processes.
- **Software verification status** `download_supervisor.validate_full_audit_summary()` returned `0` errors; `readiness.preflight(D:/osr.yaml)` passed; `docs/storage/dataset_verification_class_coverage.csv` matched `summary.json` across all `1,000` rows (`0` empty cells); `.venv` combined suite (`test_download.py`, `test_phase1_acceptance.py`, `test_phase2c_images.py`, `test_archives.py`, `test_readiness.py`, `test_pipeline.py`, `test_download_supervisor.py`) passed `80/80` in `213.409s` (`exit 0`); `scripts/regression.py --read-only` matched `7` instances and `1` diagnostic (`exit 0`); and `git diff --check` passed.
- **Known errors and limitations** Retained dataset warnings (`19` train decoder warnings, `1` PNG in `.JPEG`, `624` `XML_ID_MISMATCH`, `21,439` dog-breed `INVALID_OBJECT_WNID` exclusions across `116` classes, `959` train EXIF-0 box exclusions across `851` images, and `113` validation EXIF-0 exclusions across `79` images) remain preserved untouched under the frozen v1.2 methodology. `OSR-ImageNet-Download-Supervisor` remains enabled as a 5-minute no-op completion check unless disabled/unregistered via `Disable-ScheduledTask` or `Unregister-ScheduledTask`. Pre-existing unrelated test errors in downstream model suites (`test_convnextv2`, `test_resnet50`, `test_siglip2`, `test_standard_vit`) remain untouched out of scope.
- **Pending implementation tasks** Verify pinned HQ-SAM 2 (`e696978d60352dc9a26b12631cd91781502c6546`, `sam2.1_hq_hiera_large.pt`) and DINOv2 (`vit_giant_patch14_dinov2.safetensors`) local checkpoints/runtime, execute `src/build.py --config D:/osr.yaml --smoke` and `scripts/regression.py --config D:/osr.yaml` when ready, obtain explicit researcher approvals, and proceed to Phase 3 construction (`ImageNet-BBox`, `ImageNet-Instance-Foreground`).
- **Research decisions requiring approval** Class coverage after exclusions (`91–1,258` train / `43–50` val eligible sources per WNID), known/unknown WNID split, matched cohort and repeated-source exposure policy, production budget, dog-breed synonym conversion (if any), and explicit researcher production approval receipt before Phase 3/4 execution.
- **Paths to supporting files** [Dataset verification report](DATASET_VERIFICATION_REPORT.md), [per-class CSV](storage/dataset_verification_class_coverage.csv), [acquisition runbook](DOWNLOADS.md), [supervisor runbook](DOWNLOAD_SUPERVISOR.md), external `D:/osr.yaml`, `D:/OSR-Datasets/inventory/verified.json`, `D:/OSR-Datasets/inventory/post_download_completion.json`, `D:/OSR-Datasets/inventory/dataset-audit/summary.json`, `D:/OSR-Datasets/downloads/supervisor_state.json`.
- **Relevant Git commit identifiers** Previous checkpoint `49fce4716e370a268c7985807dcda1fb53a94bfa`; completion & verification documentation commit follows `49fce4716e370a268c7985807dcda1fb53a94bfa`.

## Persistent download supervisor and resumed training acquisition (2026-12-15)

- **Last updated** 2026-12-15 IST.
- **Current research phase** Persistent training archive acquisition (actively downloading via Windows Task Scheduler supervisor). **NOT READY** for canonical original data preparation or foreground preprocessing until `ILSVRC2012_img_train.tar` completes, promotes, passes full audit, and finalizes inventory.
- **Approved tasks** Investigate the 2026-12-13 interruption, harden status reporting without altering valid checkpoints, implement and verify a persistent self-recovering download supervisor under Windows Task Scheduler with explicit stop/resume controls and post-download verification/audit/inventory automation, fix live operational/shutdown-recovery/verification edge cases, and run the remaining training archive download.
- **Completed implementation** Implemented and hardened `scripts/download_supervisor.py` (state machine `DOWNLOADING`/`WAITING_FOR_NETWORK`/`RETRYING`/`RECHECKING`/`VERIFYING`/`USER_PAUSED`/`BLOCKED`/`COMPLETE`, single-instance `supervisor.lock` + `writer.lock` awareness, persistent `SUPERVISOR_STOP` + `STOP` integration including stop preemption during `post-check` and immediate cooperative termination during `_run_recheck()` / interrupted `resume --recheck`, safe cleanup of internal `STOP` sentinels on unexpected supervisor shutdown signals `SIGINT`/`SIGTERM`/`SIGBREAK` so OS/task recovery never falsely locks out as `USER_PAUSED`, cooperative + fallback stop handling for adopted external `writer.lock` holders on user stop, `15s/30s/60s/120s/300s` capped exponential backoff with jitter and `Retry-After` compliance, DNS/network vs temporary storage vs permanent blocker classification with scheduled-task auto-disable on permanent `BLOCKED`, 600s active-transfer stall recovery with `VERIFYING`/`RECHECKING` exemption and 60s cooperative stop margin, Windows 8.3 short-path-safe `--root` + exact script-token PID/`recheck` mode detection and adoption, speed/ETA tracking, periodic `scheduled_task` refresh with 64-bit `[int64]$i.LastTaskResult` serialization in atomic `supervisor_state.json`, active-writer mid-checkpoint in-flight byte verification up to `CHECKPOINT_BYTES + piece_length` with concurrent-checkpoint/promotion race re-read in `verify`, rotating logs, and automated post-download `download_torrent.py verify` + `audit_imagenet.py` with strict `summary.json` gates + `D:/osr.yaml` + `inventory_inputs.py --finalize` without generating any approval receipt). Updated `scripts/install_download_supervisor.ps1` (`--allow-recheck` pre-flight, `--stop-timeout 60`, skip redundant `Start-ScheduledTask` when already `Running`), `docs/DOWNLOAD_SUPERVISOR.md`, `tests/test_download_supervisor.py` (including Windows atomic `PermissionError`-safe `watch_and_flip` in `test_verifying_phase_is_exempt_from_stall_restart`), and `scripts/download_torrent.py` (completed-archive `recheck` guard, post-promotion crash recovery in `start`/`recheck`, `writer_lock_held`/`effective_statuses` in `status`, 45s open timeout + 300s piece stall guard, `Retry-After` & `SSLCertVerificationError` handling, sanitized `OSR_DIAG`/`OSR_PROGRESS` stderr diagnostics, and signal cleanup).
- **Files created or modified** `scripts/download_torrent.py`, `scripts/download_supervisor.py`, `scripts/install_download_supervisor.ps1`, `docs/DOWNLOAD_SUPERVISOR.md`, `tests/test_download_supervisor.py`, `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`.
- **Commands executed** Inspected Git identity/sync (`06139a606dcc11fc58a796f389e15b40d8d265f8` == `origin/main`), Windows Event Logs (`2026-12-13 01:00–01:30 IST`), `download_manifest.json`, and `*.torrent_state.json`; ran `tests/test_download_supervisor.py` under bare Python 3.12.10 (`28/28` pass in `48.332s`), 5x stress test on `test_verifying_phase_is_exempt_from_stall_restart` (`5/5` pass in `20s`), and combined `.venv` `unittest` across `test_download.py`, `test_phase1_acceptance.py`, `test_phase2c_images.py`, `test_archives.py`, `test_readiness.py`, `test_pipeline.py`, and `test_download_supervisor.py` (`80/80` pass in `184.666s`, `PYTHONPATH=src`); ran PowerShell AST parser check (`0` errors) and `git diff --check`; cycled live `OSR-ImageNet-Download-Supervisor` via `-Action stop` (`48,983/70,524`, `USER_PAUSED`, `Disabled`, `writer.lock` free) -> paused `-Action start` (`exit 2`) -> paused `-Action verify` (`exit 0`) -> paused `-Action install` (`Disabled`) -> `-Action resume` -> live active `-Action verify` (`exit 0`, `last_task_result: 2147946720`), `-Action status`, `-Action logs`, `Win32_Process`, and `(Get-PSDrive D).Free`.
- **Actual measured results** Confirmed `2026-12-13 01:12:11 IST` Windows Update restart (`User32/1074` by `MoUsoCoreWorker.exe`, `Winlogon/7002` at `01:12:14`) terminated the earlier interactive process 23s after the `01:11:48.636` checkpoint, leaving `writer.lock` released while `download_manifest.json` remained `"downloading"` (`28` earlier retries unconfirmed due to absent post-2026-12-09 logs). During live operation, `supervisor.log` recorded two real-world DNS/network outages (`2026-12-15 13:08:13–13:09:21 IST` at `48,823/70,524` and a 14-minute outage `2026-12-15 13:35:28–13:49:17 IST` stepping through `14.5s -> 28.1s -> 58.6s -> 115.6s -> 297.9s -> 272.2s` `WAITING_FOR_NETWORK` probes before automatically resuming at `48,977/70,524`). After clean stop/install/resume on the fixed code, supervisor `pythonw.exe` (`PID 16132`, parent `svchost.exe` `PID 2864`) and downloader `python.exe` (`PID 10824`, parent `16132`) hold `supervisor.lock` and `writer.lock` cleanly; live `-Action verify` returned `exit 0` (`last_task_result: 2147946720`); verified training progress advanced strictly after resume from `48,983/70,524` (`102,724,796,416` B) to `48,991/70,524` (`102,741,573,632` B, `69.47%`, `45,155,903,488` B / `21,533` pieces remaining, `0.05 MiB/s` current / `0.05 MiB/s` rolling avg speed after checkpoint reset, `246:49:32` ETA; +741 verified pieces above the `48,250` audit baseline). `D:` has `876,953,493,504` bytes free.
- **Software verification status** `test_download_supervisor.py` passed `28/28` under bare Python 3.12.10 (`48.332s`); combined `.venv` repository suite (`test_download`, `test_phase1_acceptance`, `test_phase2c_images`, `test_archives`, `test_readiness`, `test_pipeline`, `test_download_supervisor`) passed `80/80` (`184.666s`, `PYTHONPATH=src`); 5x repeat check of `test_verifying_phase_is_exempt_from_stall_restart` passed `5/5` (`20s`). Live Windows Task Scheduler registration, `stop`/`Disabled`/`start`-refusal/`resume`, live active `-Action verify` (`exit 0`), `UInt32` `last_task_result` (`2147946720`), `svchost.exe` independence, adopted external short-path `--root` stall and stop recovery, internal shutdown signal `STOP` cleanup and auto-resume, concurrent-checkpoint `verify` race recheck, `_run_recheck` stop on `SUPERVISOR_STOP`, real 14-minute DNS outage recovery, and post-resume verified-piece advance verified; post-reboot Task Scheduler auto-start at user logon and the real 147.90 GB completion/post-download audit execution remain verified in isolated tests/synthetic runs rather than observed on real archive completion yet.
- **Known errors and limitations** `ILSVRC2012_img_train.tar` remains actively downloading (`21,533` pieces / `45.16 GB` remaining). Because Windows ARSO is unset and credentials are never stored in scripts, post-reboot automatic resume via `InteractiveToken` occurs once the user signs back into Windows. Real end-to-end `post-check` (`audit_imagenet.py` + `inventory_inputs.py --finalize` over the real 147.90 GB archive) has not run yet because the download is still in progress. Pre-existing unrelated test errors in downstream model suites (`test_convnextv2`, `test_resnet50`, `test_siglip2`, `test_standard_vit`) remain untouched out of scope.
- **Pending implementation tasks** Allow the independent Task Scheduler supervisor to complete the remaining `45.16 GB` of `ILSVRC2012_img_train.tar`, promote to `completed/`, execute `download_torrent.py verify`, run full `audit_imagenet.py`, write `D:/osr.yaml`, and execute `inventory_inputs.py --finalize` (leaving `D:/osr_phase1.yaml` and `smoke*` untouched); thereafter sync `DATASET_VERIFICATION_REPORT.md` and `PROJECT_STATUS.md` and perform researcher review before production approval.
- **Research decisions requiring approval** Production approval receipt and downstream cohort, known/unknown split, repeated-source policy, and training budget decisions remain gated pending final post-download audit completion and researcher review.
- **Supporting paths** [Download supervisor runbook](DOWNLOAD_SUPERVISOR.md), [acquisition runbook](DOWNLOADS.md), `D:/OSR-Datasets/downloads/supervisor_state.json`, `D:/OSR-Datasets/downloads/logs/supervisor.log`, `D:/OSR-Datasets/downloads/download_manifest.json`.
- **Relevant Git commit identifiers** Initial baseline `f24f76c8dfbc889a28412c836d894202605f7eb1`; initial supervisor checkpoint `03e6813ab133f8d119dcb09c8e43421acb77bb4d`; post-review hardening commit `35890779d3a69d8d89ea32fc2ef62d35d5bd60c8`; live verification/operational fix commit `06139a606dcc11fc58a796f389e15b40d8d265f8`; shutdown-signal recovery & race-hardening commit follows `06139a606dcc11fc58a796f389e15b40d8d265f8`.

## ImageNet-1K dataset verification and research readiness (2026-12-15)

- **Last updated** 2026-12-15 IST.
- **Current research phase** Dataset acquisition verification. **NOT READY** for canonical original data preparation or foreground preprocessing.
- **Approved tasks** Audit the real CLS-LOC archives, use the separately authorized read-only validation XML archive, reconcile annotations, review comparison and capacity gates, and publish the measured evidence.
- **Completed implementation** Added a CPU-only resumable archive and XML auditor. It shares production RGB decoding and coordinate projection, records exact findings externally and exports aggregate coverage.
- **Files created or modified** `scripts/audit_imagenet.py`, `src/source_geometry.py`, `src/storage.py`, the verification report and per-class CSV, the dataset card, status and changelog.
- **Commands executed** `scripts/download_torrent.py status`, the existing read-only torrent piece verifier, `scripts/audit_imagenet.py --audit-partial`, a validation XML pass using `--validation-xml`, a checkpoint replay, the downloader unit suite, SQLite/CSV reconciliation and the production preflight guard.
- **Actual measured results** The training file remains a 101,187,584,000-byte partial, 48,250/70,524 freshly matched pieces (68.42%), with 46,709,893,120 bytes remaining. All 870,864 images in its 679 complete class tars decoded. All 50,000 validation JPEGs decoded, with the reference MD5 and ordered labels verified. Both XML archives and the devkit matched their references. The audit joined 385,853 eligible training-prefix boxes and 80,364 eligible validation boxes. `D:` had 878,505,541,632 bytes free. No active downloader was observed and the existing writer lock was acquirable.
- **Software verification status** Downloader suite passed 22/22 in 32.592 s. Exact RGB parity passed on 25 real validation photographs and coordinate parity passed on 200 cases. Both SQLite checkpoints and the 1,000-class CSV reconciled. The replay reused 679 training class checkpoints and all 50 validation batches. Production preflight rejected the missing final inventory.
- **Known errors and limitations** Full training MD5, 321 remaining class tars and 176,845 training XML/image joins are unverified. The audit preserved filename conflicts, dog-breed name labels excluded by the frozen WNID rule, decoder warnings and orientation exclusions. The external phase-one YAML still references the damaged historical validation image tar. Production outputs and the final inventory are absent.
- **Pending implementation tasks** Resume the authorized training web-seed transfer from the existing pieces in the standalone workflow. After promotion, run the full audit with the authorized validation XML, finalize the inventory with the canonical paths and verify the actual production asset and preflight gates.
- **Research decisions requiring approval** Review class coverage after exclusions, the final known/unknown split, source repetition and matched cohort, and the shared recipe and budget. A conversion of dog-breed names to WNIDs would require separate approval.
- **Supporting paths** [Dataset verification report](DATASET_VERIFICATION_REPORT.md), [per-class CSV](storage/dataset_verification_class_coverage.csv) and `D:/OSR-Datasets/inventory/dataset-audit` for detailed checkpoints and issues.
- **Git provenance** Opening checkpoint `3d95107c3d4d4178d9fc217c6e63fa504ceecb0d`. Final audit checkpoint subject “Verify ImageNet archives and document training readiness blockers”.

## ImageNet-1K dataset audit opened (2026-12-15)

- **Last updated** 2026-12-15 IST.
- **Current research phase** Dataset acquisition verification and readiness audit.
- **Approved tasks** Verify the existing CLS-LOC inputs, archive contents, annotation joins, comparative controls and storage. Preserve downloads and keep production execution outside this audit.
- **Completed implementation** Initial repository, download-state and runtime inspection.
- **Files changed** `PROJECT_STATUS.md` and `CHANGELOG.md`.
- **Commands executed** Git identity, status, history and fetch, Windows process and drive inspection, and read-only manifest, torrent-state and log inspection.
- **Measured results** Training has 48,250 of 70,524 saved verified torrent pieces, all in one prefix, and 101,187,584 of 147,897,477,120 bytes (68.42%). The completed training tar is absent. The replacement validation, devkit and training XML archives are present. Initial free space on `D:` was 878,587,772,928 bytes.
- **Software verification** Content verification is pending at this checkpoint.
- **Known limitations** The training manifest still says `downloading` with no downloader detected and a readable writer lock. The external phase-one config references the historical damaged validation image tar. The configured validation XML archive is outside the audit's allowed project.
- **Pending implementation** Verify completed inputs and the available training prefix, then publish the per-class evidence and readiness report.
- **Decisions requiring approval** Any change to the matched-cohort, class split or background comparison protocol falls outside the audit.
- **Supporting paths** [Acquisition runbook](DOWNLOADS.md), `D:/OSR-Datasets/downloads/download_manifest.json` and its `partial` and `logs` directories.
- **Git provenance** Startup `main` and fetched `origin/main` matched at `d610cce`.

## OSR implementation handoff (2026-12-11)

- **Current research phase and approved tasks** Complete the frozen-classifier S01–S08 software and static verification. Prepare the real-data workflow.
- **Completed implementation and files** Eight detector methods, six feature paths, checksummed fit/calibration artifacts, stage-specific gates, paired analysis, and the standalone scorer CLI. Added the scoring runbook and audit in Markdown and JSON. Updated six architecture runbooks, the README and the adopted-method record.
- **Commands and measured results** In-memory Python syntax compilation, module imports, `pip check`, isolated pinned dependency imports, `validate-config`, top-level and subcommand help, and Git whitespace checks passed. Read-only torrent state captured 11,850 of 70,524 verified training pieces and 24,851,251,200 of 147,897,477,120 bytes. The validation archive was marked complete in the manifest.
- **Verification status** Static only. Numerical verification, calibrated results and production evaluation are pending. No synthetic checks or fitting ran.
- **Known limitations and pending implementation work** Production remains disabled. Complete verified ImageNet acquisition and canonical construction, then obtain the approved cohort, trained checkpoint and scoring evidence. Execute real-feature parity and measurement using the runbook.
- **Research decisions requiring approval** Repeated-source and repeat plans, provisional regularization and resource controls after real-feature inspection, optional PCA sensitivity, and any exploratory inference procedures.
- **Supporting paths and Git** [Runbook](models/OSR_SCORING.md), [audit](OSR_IMPLEMENTATION_AUDIT.md), [machine-readable audit](osr-implementation-audit.json). Implementation checkpoints `9c08324` and `f461022` precede this handoff.

## Guarded OSR lifecycle checkpoint (2026-12-11)

- **Phase and approved tasks** Prepare the real-data OSR lifecycle and perform dataset-independent verification.
- **Completed implementation and files** Added `scripts/osr.py`, operation-specific production evidence, independent calibration, evaluation, paired reporting, recovery and real-feature reference checks under `src/osr/`.
- **Commands and measured results** All seven OSR subcommands displayed help. Python compiled all 14 OSR Python files in memory and imported the scoring and integration modules. Configuration validated with SHA-256 `27aa2911b454a8328bf41568d932b24e3bec67aa66c14939603e97d2f85270b4`. Production stays disabled.
- **Verification status and limitations** Static verification only. Fit, calibration, real-data verification, evaluation and bootstrap await approved real features.
- **Pending implementation and decisions** Publish the runbook and final audit. Review per-class support, numeric tolerances, memory and analysis choices after acquisition.
- **Supporting files and Git** Scorer and export checkpoint `9c083241ef6c8161a644e85a6b0a31a3a7b4a39c`. See [production evidence](PRODUCTION_APPROVAL.md) and the [OSR configuration](../configs/osr.json).


## OSR scorer and feature export checkpoint (2026-12-11)

- **Phase and approved tasks** Implement S01–S08 for frozen recognition classifiers. Execute dataset-independent checks only.
- **Completed implementation and files** Added `src/osr/` numerical estimators, configuration, artifact reader and atomic numerical packages. Extended classifier exports across the six backbones. Added `configs/osr.json` and `requirements-osr.txt`.
- **Commands and measured results** Inspected the current recognition interfaces and pinned COSTARR reference. Python in-memory syntax and import checks succeeded in Python 3.12.10. Base `pip check` reported no broken requirements. A wheel-only dry run resolved scikit-learn, threadpoolctl and joblib for Windows against the existing NumPy and SciPy.
- **Verification status and limitations** Static checks only. The shared environment lacks the optional OSR dependencies. No detector fit, calibration, numerical verification or test evaluation ran.
- **Pending implementation and decisions** Add production evidence, lifecycle commands, paired analysis and the real-feature verification handoff. Resource limits and regularization settings are provisional.
- **Supporting files and Git** See [configuration](../configs/osr.json) and [optional requirements](../requirements-osr.txt). The implementation checkpoint follows `73048ce`.


## Final six-architecture dataset-independent audit (2026-12-11)

- **Date and phase** 2026-12-11 IST. Integrated recognition software verification complete.
- **Approved scope** Targeted six-architecture integration, common production safeguards, SigLIP 2 offline verification, semantic analysis and detector readiness documentation.
- **Completed implementation** Canonical and trusted stage approval, compatible six-family feature analysis and native-mask input attribution, stable SigLIP evaluation semantics, and read-only preprocessing regression.
- **Files and supporting evidence** [Consolidated audit](ARCHITECTURE_INTEGRATION_AUDIT.md), [machine-readable evidence](architecture-integration-audit.json), [approval contract](PRODUCTION_APPROVAL.md), [semantic workflow](SEMANTIC_ANALYSIS.md) and [detector prerequisites](GENERATIVE_OSR_READINESS.md).
- **Commands executed** Pinned Python with the existing optional SigLIP dependency paths ran pip check, unittest discovery, scripts/regression.py --read-only, all configuration and help checks and git whitespace checks.
- **Measured results** 105 passed, zero failed or skipped in 157.229 s, exit 0. All 61 CLI checks passed. The read-only preprocessing regression passed seven instances and one diagnostic in 32.170 s wall time. DINOv3 full-size synthetic restart and the offline SigLIP 2 revision probe passed as detailed in the audit.
- **Software status and limits** All six families verified on software fixtures. Production data, segmentation coverage, full-run throughput, real semantic outcomes and sparse-engine parity remain unverified.
- **Research decisions and pending tasks** Complete acquisition and canonical inventory, review exact WNID split, cohorts, repeated-source sampling, stage budgets and approvals. Detector settings, silhouette or padding-only diagnostics, and rectangular policy require separate review.
- **External state and continuation** At 12:16:25 IST training had 20,438,843,392 of 147,897,477,120 verified bytes and 9,746/70,524 pieces. D: had 959,321,309,184 bytes free. Validation was complete. The downloader and its child continued under their original process identities. Use the [acquisition handoff](DOWNLOADS.md) after training archive completion.
- **Git provenance and stop point** Starting revision 8c739e4ced4de14cbca3b58cf0fedf8e96ba2402. Approval checkpoint 13147313339bf68cb30580e968a3a5b5dd2ac1b4. Verified implementation 458e456da827cf3ef9ff98bfa7eaea3712d358de equaled fetched origin/main. This evidence checkpoint is documentation only. Work stopped before production preprocessing or training.

## Shared semantic and feature checkpoint (2026-12-11)

- **Date and phase** 2026-12-11 IST, dataset-independent recognition software.
- **Approved tasks and files** Connect all six feature outputs to one [semantic analysis workflow](SEMANTIC_ANALYSIS.md) and retain the [generative detector prerequisites](GENERATIVE_OSR_READINESS.md). Added common native-mask evaluation to the DINOv3, ConvNeXt V2 and ResNet-50 entry points and retained the existing ViT, Hiera and SigLIP 2 modes.
- **Completed implementation** Feature exports carry raw classifier logits and provenance. The analysis reads both tensor and Parquet bundles, requires a known-training reference, validates matched test identities, and reports training-centroid distance, retrieval, PCA and input-view stability. Attribution partitions gradient mass across foreground, background and padding. DINOv3 keeps gradients to the input while the EMA backbone weights remain frozen. SigLIP 2 labels equivalent ranking scores in the report.
- **Verification and results** With the existing optional SigLIP 2 dependency paths, `python -B -m unittest test_siglip2 test_convnextv2 test_resnet50 test_dinov3 test_standard_vit -v` passed 43/43 in 51.754 s, exit 0. Full-size DINOv3 B/16 with one explicit synthetic SSL update, two Gram updates and two linear epochs reproduced 189 student, 189 teacher, 175 anchor, and two each current and best head tensors exactly after restart (119.914 s for the bounded probe).
- **Follow-up verification** `python -B -m unittest test_siglip2 test_standard_vit.SemanticAndCliTests test_production_approval -v` passed 8/8 in 8.306 s, exit 0, after adding training-centroid distances and the ranking-equivalence report field.
- **Known limits and decisions** Production gallery memory and actual semantic effects remain unmeasured. Silhouette and padding-only interventions and generative detector specifications await review. Rectangular preprocessing remains outside the shared native-mask protocol. Complete the full repository regression before marking the audit final.
- **Git and evidence** Authorization checkpoint `13147313339bf68cb30580e968a3a5b5dd2ac1b4`. Current checkpoint subject “Share provenance and semantic diagnostics across six classifiers”. Acquisition was observed read-only.

## Six-family production preflight checkpoint (2026-12-11)

- **Date and phase** 2026-12-11 IST, dataset-independent readiness.
- **Approved task** Align production authorization and verify the existing SigLIP 2 runtime without acquiring any weights.
- **Completed and files** Added the canonical [stage approval and dataset receipt](PRODUCTION_APPROVAL.md) for DINOv3, ConvNeXt V2, ResNet-50 and SigLIP 2. ViT and Hiera approvals now bind the model and repeated-source policy explicitly. SigLIP 2 loads from the checksummed revision snapshot and rejects invalid class indices before the loss. The [preprocessing regression](../scripts/regression.py) has a report-preserving verification mode.
- **Verification and measurements** With `PYTHONPATH=src;tests;.cache\siglip2-deps;.cache\siglip2-transitive`, the focused `python -B -m unittest test_production_approval test_siglip2 test_convnextv2 test_resnet50 test_standard_vit -v` passed 39/39 in 43.113 s, exit 0. The eight architecture-stage entry points accepted locally generated canonical fixture evidence and rejected stale approval or changed archive bytes before device/model creation. SigLIP 2 `prepare --local-only` verified the pinned SHA-256 and native architecture with offline mode set. `python -B scripts/regression.py --read-only` matched seven preserved instances and one diagnostic in 37.946 s wall time, exit 0.
- **Known limits and pending work** No production receipt was created. The verified inventory, real cohort and approved budget are outstanding. Shared feature analysis and the final regression are the next software checkpoint; detector choices and silhouette/padding probe definitions await scientific approval.
- **Evidence and Git** [Historical five-family evidence](ARCHITECTURE_INTEGRATION_AUDIT.md) and [SigLIP 2 runbook](models/SIGLIP2.md). Base `8c739e4ced4de14cbca3b58cf0fedf8e96ba2402`; checkpoint subject “Enforce canonical production approval across recognition stages”. The active downloader was observed read-only.

## Architecture 06 SigLIP 2 verification (2026-12-11)

- **Date** 2026-12-11 IST.
- **Phase** Dataset-independent model and workflow verification.
- **Approved scope** SigLIP 2 Base/16 at 224 pixels, paired original and foreground fine-tuning and a pretrained reference evaluation.
- **Completed implementation** Registered the native vision tower, checksum-pinned initialization, frozen text cache, class-aware sigmoid training, rotating checkpoints, shared OSR and visual evaluation, feature export, controlled background probes and Windows CLI.
- **Files changed** Added [configuration](../configs/siglip2.json), [optional dependencies](../requirements-siglip2.txt), [CLI entry point](../scripts/siglip2.py), [classifier](../src/models/siglip2.py), [training and analysis package](../src/siglip2/), [tests](../tests/test_siglip2.py) and [runbook](models/SIGLIP2.md). Updated the shared classifier registry, README, experiment plan, implementation record and milestone records.
- **Commands executed** With the pinned Windows Python runtime and optional dependencies installed, ran `python -B -m unittest discover -s tests -v`, `python -B -m unittest test_siglip2 -v`, `python -B scripts/regression.py`, `python -B scripts/siglip2.py validate-config`, `prepare --local-only`, `cache-text` twice, and `evaluate --profile SIGLIP2-PRETRAINED` with a generated cohort. Checked help for all eight SigLIP 2 commands and probed the training authorization gate.
- **Measured results** The repository suite passed 104 of 104 in 244.263 seconds, and the final targeted suite passed 4 of 4 in 11.204 seconds. Both exited 0. The preprocessing replay matched seven instances and one diagnostic. The absent training authorization returned exit 2. Matched CPU fixture training completed four optimizer steps and 16 exposures per run. Resumption reproduced the uninterrupted model tensors exactly. The six evaluation cells reused a common cache and held each checkpoint's thresholds constant across the two test views.
- **Software verification** The official 1,500,800,904-byte weight file loaded with no missing or mismatched keys. Verified 375,187,970 total, 92,884,226 trainable and 282,303,744 frozen parameters. A three-image forward matched the official FP32 logits to a maximum difference of `1.9073486328125e-06`. One FP16 CUDA optimizer update changed patch and attention-pooling weights and left the text tensors byte-identical with zero text gradients. The real tokenizer cached two FP32 768-dimensional vectors and reused the cache on the second CLI invocation. The pretrained reference evaluated six scores over two generated calibration images and three generated test images. The devkit name-collision check covered all 1,000 leaf synsets. The first cache-corruption test exposed Windows memory-map ownership of returned vectors. Cloning the small vectors on read released the file and the verified test subsequently passed.
- **Limitations and external state** The reference grid is fixed. Optional retrieval holds its visual gallery in host memory. The current environment has no production paired cohort or trained checkpoint. At 11:49:40 IST the existing training transfer recorded 19,163,774,976 verified bytes and 9,138 of 70,524 pieces. The partial length was 19,170,066,432 bytes and D: had 960,596,377,600 bytes free. The downloader and child were active and `writer.lock` was present. Validation remained complete at 6,744,924,160 bytes and 3,217 of 3,217 pieces with SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`.
- **Pending implementation and execution** Complete dataset verification and construction. Run production cohort preflight and measure resource use, including sample multiplicity and exposure counts. Then execute the two approved budgeted fine-tuning profiles and report held-out and perturbation results including the pretrained reference.
- **Research decisions requiring approval** Production cohort, class split, resource budget and any variable-resolution or additional preprocessing adaptation. Fixed-resolution original-versus-foreground implementation is verified.
- **Supporting paths** [Methodology §13](IMPLEMENTATION_RECORD.md#13--siglip-2-base16-recognition), [PowerShell runbook](models/SIGLIP2.md), [approved experiment scope](EXPERIMENT_PLAN.md#architecture-06-pretrained-comparison--2026-12-11) and [acquisition handoff](DOWNLOADS.md).
- **Git provenance and stop point** Scope checkpoint `296b4134f86d2bd736d8abc5b7791fd074b94862`. Implementation checkpoint subject “Integrate pretrained SigLIP 2 open-set recognition”. Stopped at the dataset-independent boundary with the existing acquisition process left running.

## Architecture 06 authorization (2026-12-11)

- **Date** 2026-12-11 IST.
- **Phase** Dataset-independent recognition implementation.
- **Approved scope** Integrate pretrained SigLIP 2 Base/16 at 224 pixels for two matched fine-tuning profiles and a pretrained reference evaluation.
- **Completed work** Identified existing paired data, checkpoint, metrics and classifier interfaces. Resolved the public official checkpoint revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`.
- **Files changed** This status entry and the changelog.
- **Commands executed** Inspected repository identity, branch, diff and recent history, fetched `origin`, compared histories and read the external download manifest.
- **Measured results** Local `main` and `origin/main` had zero divergent commits. Validation was complete at 6,744,924,160 bytes. Training was downloading at 18,341,691,392 verified bytes and 8,746 of 70,524 pieces.
- **Software verification** Repository baseline identified. Architecture 06 software checks have yet to run.
- **Limitations** Production datasets are unavailable. The active transfer and its writer lock were left in place.
- **Pending** Implement the paired fine-tuning and evaluation paths, then verify with fixtures and the official checkpoint.
- **Research decisions** Coordinated production cohort and execution remain subject to existing project review.
- **Supporting paths** [Experiment plan](EXPERIMENT_PLAN.md) and [official checkpoint](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2).
- **Git provenance** Started from `56b1607` on synchronized `main`.

## Five-architecture pre-training audit (2026-12-11)

- **Date and phase** 2026-12-11 IST. Architecture integration and synthetic software verification complete.
- **Approved scope** Integrate Standard ViT, complete Hiera scratch supervision and audit all five recognition pipelines before production.
- **Completed implementation** Standard ViT merge, guarded Hiera pipeline, common classifier interface, paired DINOv3 feature export, checkpoint provenance and OSR score validation. The archive manager continued in its own process.
- **Files and supporting evidence** [Audit and acceptance matrix](ARCHITECTURE_INTEGRATION_AUDIT.md), [machine-readable results](architecture-integration-audit.json), [Hiera](models/HIERA.md), [DINOv3](models/DINOV3.md), [ConvNeXt V2](models/CONVNEXTV2.md), [ViT](STANDARD_VIT_TRAINING_PROTOCOL.md) and [ResNet-50](models/RESNET50.md).
- **Commands executed** Set PYTHONPATH=src and ran python -B -m unittest discover -s tests -v using the pinned sibling environment. Also ran all five CLI validation and help matrices, five fail-closed probes, warmed synthetic resource scripts, and staged/working-tree whitespace checks.
- **Measured results** 100 passed, zero failed or skipped, 246.108 s, exit 0. All 49 help/config checks passed, and all five gate probes stopped with exit 2. Full Hiera restart matched all 301 tensors. The reduced paired DINOv3 probe reproduced 133 Gram state tensors per profile and current/best linear heads. Seven existing foreground views replayed read-only.
- **Software verification status and limits** Synthetic software verified at 5d0f705d0f660a40ee35f97b1dbb909cc1e81027. Production datasets, full-size throughput, rectangular policy adoption, semantic validity and trained-model outcomes remain pending. See the acceptance matrix for family-specific boundaries.
- **Questions requiring review** Known/unknown WNID split, matched cohort and repeated-source weighting, E1–E5 transform/matching/noise decisions, validation/calibration and production budgets. The audit records original framing, scale, padding and DINOv3 local crop coverage as distinct interpretation risks.
- **External state and continuation** At 11:13:47 IST, training had 17,704,157,184 verified bytes of 147,897,477,120 and 8,442/70,524 pieces. D: had 962,039,742,464 bytes free, the downloader and child were active, and writer.lock was present. Validation was complete. Use the [acquisition handoff](DOWNLOADS.md) for verification and inventory finalization after the train archive completes.
- **Git provenance** Merge 5588ab7b95f1717385cb0d00167af649509eba67, verified implementation 5d0f705d0f660a40ee35f97b1dbb909cc1e81027. At 11:12:37 IST main and the integration remote matched that implementation. This evidence checkpoint is documentation only.

## Guarded Hiera and shared architecture integration (2026-12-11)

- **Date and phase** 2026-12-11 IST, synthetic architecture integration.
- **Approved work** Complete Hiera scratch supervision and resolve shared integration defects. Preserve model sizes, FCMAE reconstruction and the guarded study conditions.
- **Completed implementation and files** Added [Hiera CLI and profiles](models/HIERA.md), [classifier adapter](../src/models/classification.py) and [DINOv3 feature export and paired run controls](models/DINOV3.md). Bound DINOv3 and ConvNeXt resume to code and runtime, and hardened shared validation of labels and scores.
- **Commands and results** With `PYTHONPATH=src;tests`, `python -B -m unittest test_hiera test_standard_vit test_dinov3 -v` passed 30/30 in 36.602 s. The subsequent `python -B -m unittest test_convnextv2 test_resnet50 test_dinov3 -v` passed 21/21 in 82.998 s. Both exited 0 with no skips. Full Hiera BF16 on synthetic cohorts shared its paired initial state and reproduced 301/301 model tensors after restart.
- **Verification boundaries and known errors** The changes are dataset independent. Reader and runtime gates differ by family. Earlier checkpoints without required restart metadata remain readable for compatible evaluation. DINOv3 and ConvNeXt V2 production stages need a reviewed cohort and budget.
- **Pending tasks and decisions** Review actual resource and crop/mask behavior, repeated exposures, class boundaries, evaluation transforms and any move to rectangular buckets before production. Complete repository regression and document the integrated result before publishing main.
- **Evidence and Git identifiers** [Hiera runbook](models/HIERA.md), [DINOv3 runbook](models/DINOV3.md). Base merge 5588ab7b95f1717385cb0d00167af649509eba67. This checkpoint subject is “Complete guarded Hiera training and shared architecture interfaces”.

## Standard ViT integration checkpoint (2026-12-11)

- **Date and phase** 2026-12-11 IST, dataset-independent architecture integration.
- **Approved work and starting revision** Integrate the Standard ViT feature branch with clean `origin/main` at `a02454bd33b66aa2265de60cbc21641f059ad44f`. Its merge base with `185e6ed6c3e1102e3c5ebb1c92f255e2d38ffebf` was `4f130c6e7a0ca13ba2602cca9bf36b56cd9ceeea`.
- **Completed and files** Retained the newer shared [cohort](../src/standard_vit/data.py) and [scoring](../src/standard_vit/metrics.py) functions, included the full [Standard ViT runner](../scripts/standard_vit.py), and reconciled documentation and the two study scopes.
- **Commands and results** `PYTHONPATH=src`, then `python -B -m unittest discover -s tests -v` with the pinned sibling environment. Started 10:49:20 IST, 99 passed, zero failed or skipped in 179.490 seconds, exit 0. `git diff --cached --check` passed.
- **Pending and limitations** Hiera training integration, architecture and cross-family audit, and production validation remain pending at this checkpoint. Real-data cohort and budgets still require review. See [plan](EXPERIMENT_PLAN.md) and [ViT runbook](STANDARD_VIT_TRAINING_PROTOCOL.md).
- **Git provenance** Merge checkpoint subject “Integrate guarded Standard ViT with architecture main”. Existing transfer scripts and configs have no merge changes.

## Foreground-aware FCMAE and Architecture 04 audit (2026-12-11)

- **Scope and start state** The researcher authorized a dataset-independent audit and foreground-aware loss for the two existing ConvNeXt V2 profiles. Local and fetched remote `main` matched at `4bf2bcd`, including the newer verified ResNet-50 commit. The working tree was clean.
- **Completed** Verified the pinned Base encoder, dense masking and one-block decoder. Added foreground-weighted loss and target statistics, packed-mask inspection, fractional-weight accumulation, coverage and diagnostics, and objective-bound checkpoints. The immutable preprocessing parameters and classification inference path are preserved.
- **Files** [FCMAE math](../src/convnextv2/fcmae.py), [mask loader](../src/convnextv2/data.py), [stage trainer](../src/convnextv2/trainer.py), [diagnostics](../src/convnextv2/diagnostics.py), [tests](../tests/test_convnextv2.py), [recipe](../configs/convnextv2.json), [smoke configuration](../configs/convnextv2.smoke.json) and [Windows runbook](models/CONVNEXTV2.md). The shared cohort reader now exposes a switch so training geometry reporting is optional for the standard FCMAE baseline.
- **Verification** The final Architecture 04 suite passed 12 tests in 15.313 seconds (exit 0). The repository suite passed 82 tests in 142.150 seconds (exit 0), and the Architecture 04 suite was rerun after retaining the legacy diagnostic JSON fields. Both configs parsed and each subcommand returned help with exit 0. The tests cover analytical pixel weights, zero direct gradients outside scored pixels, independent foreground target statistics, fractional and empty micro-batches, exact same-host resume, EXIF/flip/letterbox alignment, corrupt-mask and identity failures, and a spawned DataLoader worker.
- **Software corrections** The first architecture test expected PyTorch's GELU class; timm supplies an equivalent wrapper, now checked against the GELU equation. A direct module import exposed Windows DLL ordering with PyArrow loaded before PyTorch. Import order was corrected. The mask reader now explicitly closes main-process Parquet handles so Windows can release temporary metadata files after verification.
- **CUDA measurements** The full Base check on RTX 4000 Ada used FP16 autocast at 224 × 320. Output was `[1,70,3072]` with 6,124 scored foreground pixels. Direct outside-selection gradient count was zero. Finite, nonzero stem, decoder and mask-token gradients were confirmed. Peak allocation was 1,027,764,736 bytes and peak reservation was 1,075,838,976 bytes. A warmed loss-only forward/backward benchmark averaged 1.814 ms and 3,888,640 incremental peak bytes for the standard loss, and 2.106 ms and 4,517,888 bytes for the foreground loss.
- **CPU measurements** The sequential preflight audited 13 synthetic instances in 19.29 ms. Repeated loading of eight tiny original images averaged 0.854 ms per image without masks and 1.811 ms with lazy mask lookup, unpacking and alignment. These timings are fixture measurements. Dense encoder and decoder compute covers the full configured grids. Peak production memory, cache behavior and throughput remain pending.
- **External state** Validation was recorded complete at 6,744,924,160 bytes and 3,217 of 3,217 pieces with SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`. The training manifest at 10:37:01 IST recorded 16,194,207,744 of 147,897,477,120 verified bytes and 7,722 of 70,524 pieces. The partial's logical length was 16,208,887,808 bytes, D: had 963,549,691,904 free bytes, and the downloader and its child and lock were present. The observation was read-only.
- **Limits and pending work** MinkowskiEngine parity and production mask/memory performance remain unverified. Known/unknown split and matched cohort approval, acquisition and preprocessing, preflight on real records, scheduling and hardware budgets, and the two actual training/evaluation runs remain pending. The shared design estimates the preprocessing effect under the approved objective. Assessing the objective itself requires a separately approved ablation.
- **Next step and stop point** Use the [PowerShell runbook](models/CONVNEXTV2.md) after production inputs and the paired budget are approved. Stopped after synthetic verification with the existing downloader left running.
- **Git provenance** Implementation checkpoint `4695562b7632b0cf792699308b0572f5bdf725db`. Documentation checkpoint subject “Document foreground-aware FCMAE audit and verification”.

### Verification commands

~~~powershell
$python = "..\test research\.venv\Scripts\python.exe"
$env:PYTHONPATH = "src"
& $python -B -m unittest discover -s tests -p test_convnextv2.py -v
& $python -B -m unittest discover -s tests -v
& $python -B scripts/convnextv2.py validate-config
& $python -B scripts/convnextv2.py validate-config --config configs/convnextv2.smoke.json
foreach ($action in @("pretrain", "finetune", "evaluate", "features", "reconstruct")) {
    & $python -B scripts/convnextv2.py $action --help
}
git diff --check
~~~

<details>
<summary>Synthetic CUDA verification and loss overhead</summary>

~~~powershell
@'
import time
import torch
from models import build_convnextv2_base
from convnextv2.fcmae import FCMAE, patchify, reconstruction_loss_terms, spatial_mask, weighted_reconstruction_terms
torch.set_num_threads(2)
torch.manual_seed(42)
device = torch.device('cuda:0')
model = FCMAE(build_convnextv2_base(2).encoder).to(device).eval()
images = torch.randn(1, 3, 224, 320, device=device)
valid = torch.ones_like(images[:, :1], dtype=torch.bool)
valid[..., :8] = False
foreground = torch.zeros_like(valid)
foreground[..., 44:160, 65:210] = True
with torch.autocast('cuda', dtype=torch.float16):
    prediction, hidden = model(images, valid=valid)
foreground_masked = patchify(valid & foreground & spatial_mask(hidden, 32)).repeat_interleave(3, -1)
prediction.retain_grad()
value, weight = weighted_reconstruction_terms(
    images, prediction, hidden, valid, foreground, True,
    background_weight=0., target_normalization='foreground',
)
(value / weight).backward()
assert torch.isfinite(value) and prediction.grad[foreground_masked].abs().sum() > 0
assert torch.count_nonzero(prediction.grad[~foreground_masked]) == 0
for p in (model.encoder.stem[0].weight, model.decoder.conv_dw.weight, model.mask_token):
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
print(dict(gpu=torch.cuda.get_device_name(), output=list(prediction.shape), weight=int(weight),
           peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
           direct_grad_outside_selection=int(torch.count_nonzero(prediction.grad[~foreground_masked]))))
def measure(weighted):
    def loss():
        p = prediction.detach().requires_grad_()
        if weighted:
            n, d = weighted_reconstruction_terms(images, p, hidden, valid, foreground, True,
                                                background_weight=0., target_normalization='foreground')
        else:
            n, d = reconstruction_loss_terms(images, p, hidden, valid, True)
        (n / d).backward()
    for _ in range(5):
        loss()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(20):
        loss()
    torch.cuda.synchronize()
    return dict(milliseconds=round((time.perf_counter() - start) * 50, 3),
                incremental_peak=torch.cuda.max_memory_allocated() - base)
print(dict(standard_loss=measure(False), foreground_loss=measure(True)))
'@ | & $python -B -
~~~

</details>

<details>
<summary>Synthetic CPU mask retrieval timing</summary>

~~~powershell
$env:PYTHONPATH = "src;tests"
@'
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from convnextv2.data import PackedMaskIndex, BucketDataset
from convnextv2.config import DEFAULT, load_config
from dinov3.data import read_study
from test_dinov3 import fixture
from test_convnextv2 import with_mask_geometry
with TemporaryDirectory() as temp:
    root = Path(temp)
    data = fixture(root)
    manifest = root / 'annotations' / 'metadata.parquet'
    with_mask_geometry(manifest)
    samples, _, _, _, _ = read_study(data)
    start = time.perf_counter()
    index = PackedMaskIndex(manifest, samples)
    report = index.audit(samples)
    print(dict(instances=len(samples), audit_ms=round((time.perf_counter() - start)*1000, 2),
               invalid=report['invalid_instances']))
    settings = load_config(DEFAULT.with_name('convnextv2.smoke.json'))['input']
    for current in (None, index):
        dataset = BucketDataset(samples, {'known_train'}, 'original', settings, masks=current)
        start = time.perf_counter()
        for _ in range(120):
            for i in range(len(dataset)):
                dataset[i]
        print(dict(mask=bool(current), mean_sample_ms=round(1000*(time.perf_counter()-start)/(len(dataset)*120), 3)))
    index.close()
'@ | & $python -B -
~~~

</details>

## Standard ResNet-50 V1.5 (2026-12-10)

- **Last updated** 2026-12-10 IST.
- **Research phase** Architecture 05 software implementation and synthetic verification. The checked-out `main` started clean at `160361422c4698d2fcee6eeec40c3ff2181ffc07` and matched `origin/main` after fetch. The separate ViT branch had unmerged work and was inspected read-only for available shared tools.
- **Approved scope** TorchVision ResNet-50 from scratch, paired original and foreground cross-entropy profiles, reusable OSR and feature interfaces, lightweight verification, documentation and synchronization.
- **Completed implementation** Standard trainable V1.5 backbone and K-way head, pooled and intermediate features, a gradient-capable Grad-CAM target, a shared cohort and input recipe, per-repeat initialization binding, single-device SGD, known-validation checkpoint selection, epoch resume, and MLS and negative-energy cross-evaluation and feature export. `ResNet-E1` through `ResNet-E4` identify the four train/test combinations for these two profiles.
- **Files** Added [model](../src/models/resnet50.py), [training and evaluation package](../src/resnet50/), [recipe](../configs/resnet50.json), [Windows entry point](../scripts/resnet50.py), [acceptance tests](../tests/test_resnet50.py) and [runbook](models/RESNET50.md). Updated the model exports, shared bucket seeding, checkpoint and optimizer helpers, shared scoring, implementation record and changelog.
- **Commands executed** Set `PYTHONPATH=src` and used the pinned Python environment for `python -B -m unittest discover -s tests -p test_resnet50.py -v` and `python -B -m unittest discover -s tests -v`. Also ran `python -B scripts/resnet50.py validate-config`, each action's `--help`, synthetic subprocess `train` and `evaluate` with one spawned DataLoader worker, an inline FP16 CUDA check and `git diff --check` plus `git diff --cached --check`.
- **Measured results** 25,557,032 parameters at K = 1,000 and 23,512,130 at K = 2. Tests verified `[B, 2048]` embeddings and `[B, K]` logits at 224 × 224 and 224 × 320, stage channels 256/512/1024/2048, native TorchVision logits parity, paired initialization fingerprints, trainable gradients, all four synthetic evaluations, Parquet identity and known-training feature export. Resuming at an epoch boundary gave bitwise equality for every model tensor, including BatchNorm buffers, against the uninterrupted CPU run.
- **Software verification** Focused suite 4/4 in 15.032 s, exit 0. Full suite 77/77 in 153.344 s, exit 0. Native Windows train and evaluate completed with one spawned DataLoader worker on a synthetic cohort. On the RTX 4000 Ada, the FP16 check forced one gradient overflow and confirmed retry produced a finite objective and one BatchNorm update. That timed segment took 1.430 s and included a 224 × 320 inference with logits `[1, 2]` and embeddings `[1, 2048]`. Python 3.12.10, PyTorch 2.10.0+cu128 and TorchVision 0.25.0+cu128 were used.
- **Errors and limitations** The first focused run stopped on `WinError 1114` when the test loaded PyArrow ahead of Torch. Changing the test's import order resolved it. Resume is at the last published epoch and requires the same software/device. The physical batch may be smaller within a rectangular bucket. Source matching and label checks are limited to available annotations and canonical identities. Density scoring has no verified shared Gaussian or GMM implementation or approved covariance recipe on `main`. COSTARR has no verified shared implementation. Feature artifacts expose the inputs needed for future scoring and semantic analysis.
- **Pending work** Complete production inputs and build both datasets. Run full supervised training and evaluation once the real cohort and settings are approved. Fit any future density model or projection using known training inputs. Then run semantic projection, class geometry, source-aware retrieval, background-only and swap probes, and trained-model attribution. The model interface and alternate-image evaluator are available. Real interventions require reviewed image sets, masks and correspondences. Per-difficulty results require supplied test-class difficulty groups.
- **Research decisions requiring approval** Final production known and unknown class split, reviewed matched cohort and repeated-source exposure policy, approved validation image condition and operational budget. Rectangular bucket adoption in the global plan and density-estimation choices remain pending methodological review.
- **Dataset and process snapshot** The manifest records validation complete at 6,744,924,160 bytes and 3,217/3,217 pieces, with SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`. At 17:53:20 IST the training manifest recorded 15,690,891,264 of 147,897,477,120 verified bytes and 7,482 of 70,524 pieces. The partial's observed logical length was 15,697,182,720 bytes. Training archive SHA-256 was pending. D: had 964,068,179,968 bytes free. The standalone download Python processes were active and `writer.lock` was present. This checkpoint read acquisition metadata and stopped after synthetic validation without starting production training, acquisition or preprocessing.
- **Supporting files** [Implementation record](IMPLEMENTATION_RECORD.md#11--standard-resnet-50-v15), [experiment plan](EXPERIMENT_PLAN.md), [acquisition](DOWNLOADS.md) and [exact PowerShell continuation commands](models/RESNET50.md).
- **Git provenance** Base `160361422c4698d2fcee6eeec40c3ff2181ffc07`. The ResNet-50 code, verification and handoff checkpoint is titled “Implement and verify paired scratch ResNet-50”.

## ConvNeXt V2-Base and FCMAE (2026-12-10)

- **Authorization and stop point** Architecture 04 software implementation and synthetic verification for `CNX-E01` and `CNX-E02`. The checked-out branch was clean at `b0ed6ef`, and `git fetch origin` confirmed zero commits of divergence from `origin/main`. The work stopped before production training, download intervention or dataset construction.
- **Delivered** Scratch Base model, dense masked FCMAE, strict encoder transfer, trainable fine-tuning, variable input buckets, separate restartable stages, shared MLS and paired cross-evaluation, checkpoint feature export, and reconstruction metrics and grids.
- **Files** [Model wrapper](../src/models/convnextv2.py), [stage implementation](../src/convnextv2/), [Windows CLI](../scripts/convnextv2.py), [recipe](../configs/convnextv2.json), [smoke recipe](../configs/convnextv2.smoke.json), [synthetic suite](../tests/test_convnextv2.py), [implementation record](IMPLEMENTATION_RECORD.md#10--convnext-v2-base-and-fcmae) and [PowerShell runbook](models/CONVNEXTV2.md).
- **CPU software verification** The focused suite passed 7 tests in 24.015 seconds. The final full regression suite passed 73 tests in 150.000 seconds (exit 0). It includes checks for Base depth, width and parameter count, dense feature and logits dimensions, GRN with nonzero affine parameters, four patch grids, loss and gradients on synthetic inputs, strict transfer, variable bucket shapes, one spawned loader worker, source-annotation rejection, corruption detection, and bitwise same-host restart of both stages with stochastic depth enabled. A reduced encoder completed all four synthetic training/test image-condition combinations and wrote Parquet, JSON and reconstruction PNG outputs.
- **CUDA verification** A randomly initialized, full Base FCMAE produced `[1, 70, 3072]` predictions and 42 hidden patches for `[1, 3, 224, 320]`. FP16 autocast gave finite loss and nonzero finite stem, decoder and mask-token gradients. Perturbing hidden pixels changed neither visible encoder features nor decoder predictions with `atol=0, rtol=0`. The check took 1.904 seconds, with 1,208,638,464 bytes allocated and 1,268,776,960 bytes reserved at peak on an NVIDIA RTX 4000 Ada Generation with 20,475 MiB total. This check covers forward, leakage comparisons and backward, without AdamW state or data loading.
- **CLI verification** Both recipe files parsed. All five stage and evaluation subcommands returned usage with exit 0 on `--help`. The first focused run exposed an Arrow tensor conversion and an ambiguous unexpected-transfer-key message. The corrected tests exercise both failures.
- **Method and implementation limits** The annotation audit can detect only labeled objects. Dense tensors carry full-grid compute and memory. New letterbox pixels are excluded from the shared objective. Existing canonical black backgrounds remain eligible image content. The current interface uses a reviewed matched-instance exposure list, so one original source may appear more than once. Resume granularity is the last published optimizer update. Exact restart across hardware or dependency changes was not verified.
- **Validation archive** The manifest records complete at 6,744,924,160 bytes and 3,217 of 3,217 pieces. SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`. This architecture work did not reverify the archive.
- **Acquisition snapshot** The training manifest at 17:42:13 IST recorded 14,986,248,192 of 147,897,477,120 verified bytes and 7,146 of 70,524 pieces. Its final SHA-256 was pending. The standalone Python writer and its child were active and `writer.lock` was present. The partial's logical length was 14,992,539,648 bytes and D: had 964,772,823,040 bytes free.
- **Dataset-dependent work** Finalize the known/unknown split and reviewed cohort, finish and verify production inputs, confirm valid mask coverage, and profile end-to-end throughput, optimizer memory and step budgets across approved buckets on the actual dataset. Then run the authorized two FCMAE stages, fine-tuning stages, paired MLS evaluation and semantic representation analysis. Real training and metrics are pending.
- **Git provenance** Implementation checkpoint `39806111023f880f90914b0a2c10e839cf6119a1`. Verification and handoff checkpoint subject “Record ConvNeXt V2 verification and handoff”.
- **Continuation** Use the [PowerShell runbook](models/CONVNEXTV2.md) after data and budget approval. It gives the pretrain, fine-tune, resume, evaluation, feature export and visualization commands for both profiles.

### Verification commands

~~~powershell
$python = "..\test research\.venv\Scripts\python.exe"
$env:PYTHONPATH = "src"
& $python -B -m unittest discover -s tests -p test_convnextv2.py -v
& $python -B -m unittest discover -s tests -v
& $python -B scripts/convnextv2.py validate-config
& $python -B scripts/convnextv2.py validate-config --config configs/convnextv2.smoke.json
foreach ($action in @("pretrain", "finetune", "evaluate", "features", "reconstruct")) {
    & $python -B scripts/convnextv2.py $action --help
}
git diff --check
~~~

<details>
<summary>Full Base synthetic CUDA check</summary>

~~~powershell
@'
import time
import torch
from models import build_convnextv2_base
from convnextv2.fcmae import FCMAE, reconstruction_loss_terms, spatial_mask, masked_encode
torch.set_num_threads(2)
from standard_vit.repro import initialize_rng
device = torch.device('cuda:0')
initialize_rng('convnextv2_cuda_check', device)
model = build_convnextv2_base(2).to(device)
mae = FCMAE(model.encoder).to(device).eval()
images = torch.randn(1, 3, 224, 320, device=device)
valid = torch.ones_like(images[:, :1], dtype=torch.bool)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
with torch.autocast('cuda', dtype=torch.float16):
    pred, hidden = mae(images)
    numerator, count = reconstruction_loss_terms(images, pred, hidden, valid, True)
    loss = numerator / count
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    changed = images.masked_fill(spatial_mask(hidden, 32), 10)
    pred2, _ = mae(changed, hidden=hidden)
    visible1 = masked_encode(mae.encoder, images, hidden)
    visible2 = masked_encode(mae.encoder, changed, hidden)
    torch.testing.assert_close(visible1, visible2, atol=0, rtol=0)
    torch.testing.assert_close(pred, pred2, atol=0, rtol=0)
loss.backward()
for p in (mae.encoder.stem[0].weight, mae.decoder.conv_dw.weight, mae.mask_token):
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
torch.cuda.synchronize()
print({'device': torch.cuda.get_device_name(), 'shape': list(pred.shape), 'masked_patches': int(count),
       'finite_loss': bool(loss.isfinite()), 'seconds': round(time.perf_counter() - start, 3),
       'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
       'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'leakage_atol': 0, 'leakage_rtol': 0})
'@ | & $python -B -
~~~

</details>

## DINOv3 Windows training and evaluation (2026-12-10)

- **Phase and authorization** Dataset-independent implementation of scratch DINOv3-E1 (original, project E1) and DINOv3-E2 (foreground, project E4).
- **Completed** Native single-device multi-crop SSL, iBOT masking, optional separate Gram anchoring, atomic checkpoint recovery, linear probe selection and MLS evaluation. Shared paired-data, reproducibility and metric modules were brought over from `185e6ed` on the standard ViT branch without importing its experiment runner. The annotation audit adds an opt-in all-known XML check for DINOv3.
- **Files** [Recipe](../configs/dinov3.json), [entry point](../scripts/dinov3.py), [DINOv3 implementation](../src/dinov3/), [shared ViT modules](../src/standard_vit/), [synthetic tests](../tests/test_dinov3.py), [recognition record](IMPLEMENTATION_RECORD.md#09--dinov3-recognition) and [change log](CHANGELOG.md).
- **Software verification** With `PYTHONPATH=src`, `python -B -m unittest discover -s tests -p test_dinov3.py -v` passed all five focused checks in 10.066 s. The final `python -B -m unittest discover -s tests -v` run passed all 66 checks in 124.889 s (exit 0). An initial combined run caught an expanded Hiera wildcard export list. The final API preserves that list and exposes DINOv3 via explicit imports. `python -B scripts/dinov3.py validate-config`, each training and evaluation command's `--help`, and Git diff whitespace checks passed. The checks used synthetic inputs and temporary checkpoints.
- **Runtime** Windows 11 build 26200, Python 3.12.10, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, CUDA 12.8 and NVIDIA driver 580.97. One RTX 4000 Ada reported 20,475 MiB total, 20,180,893,696 bytes free after CUDA initialization and native BF16. Existing NumPy 1.26.4, Pillow 13.0.0 and PyArrow 17.0.0 were used.
- **Measured GPU pilot** For B/16 with the configured heads, the student and teacher each have 91,962,624 parameters and only the student is trainable. Two synthetic FP32 updates used micro-batch 4, accumulation 8, two 224-pixel global crops and four 96-pixel local crops. The second update took 2.95 s at 10.86 synthetic source images/s. Peak allocation was 2,427,135,488 bytes and peak reservation was 2,659,188,736 bytes. The second timing includes forward, backward, AdamW and EMA with tensors already on the GPU. The actual decode, DataLoader and checkpoint costs remain unmeasured. Keep B/16 for the first approved pilot on this hardware.
- **Precision checks** A short S/16 CUDA check completed an update with BF16. FP16 completed an update after seven loss-scale reductions from 65,536 to 512. Those skipped FP16 updates left the teacher unchanged. S/16 has 27,109,248 parameters per network with the configured heads.
- **Acquisition snapshot** At 17:19 IST the manifest recorded validation complete at 6,744,924,160 bytes, with SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`. The active training transfer recorded 13,895,729,152 verified bytes of 147,897,477,120 and 6,626 of 70,524 pieces. The partial's logical length was 13,899,923,456 bytes. The standalone writer was active, `writer.lock` was present and D: had 965,846,564,864 free bytes. The download continued while this checkpoint used synthetic data.
- **Limitations** The pilot recipe uses 4,096 prototypes per head, hidden width 1,024 and four local crops. The reference uses 65,536 prototypes, hidden width 2,048 and eight local crops with a ViT-L and distributed training. The 1,000-step initial budget is a resource-conscious starting configuration awaiting production approval. Full training throughput, long-run stability, ImageNet accuracy, OSR performance and high-resolution adaptation remain pending.
- **Dataset and research decisions** The training archive and canonical dataset builds must finish. Supply the shared approved source-group cohort, class split and validation selection condition. Review source and class exposure counts, mask coverage, common-test transforms and the actual paired training budget before the production launch. Synthetic checks do not supply these decisions.
- **Git provenance** Backbone/objective checkpoint `f630826637b1eb213133eba3d8048a0ff0de7491`. Integration checkpoint subject “Train and evaluate paired DINOv3 profiles on native Windows”.

### Future PowerShell commands

Run from the repository root with the existing pinned Python environment active. Store checkpoints and metrics outside Git. Use one dataset JSON for both profiles. It needs six fields: `bbox_root`, `foreground_root`, `class_split`, `cohort`, `sampling` and `selection_condition`. Paths resolve relative to that JSON. The foreground root must contain `annotations/metadata.parquet` and the two canonical split lists. Use the shared ViT WNID split JSON and approved cohort CSV with `instance_id,partition` columns. Set `sampling` to `matched_instance_exposures` only after approving that exposure list. Set `selection_condition` to the approved common validation input (`original` or `foreground`).

```powershell
$py = 'python'
$recipe = 'configs/dinov3.json'
$study = 'D:/OSR-Study'
$runRoot = "$study/dinov3"
$common = @('--config', $recipe, '--data', "$study/dataset.json", '--device', 'cuda:0')
$original = $common + @('--profile', 'DINOv3-E1', '--run-dir', "$runRoot/original")
$foreground = $common + @('--profile', 'DINOv3-E2', '--run-dir', "$runRoot/foreground")

& $py -B scripts/dinov3.py validate-config --config $recipe

# Original
& $py -B scripts/dinov3.py ssl @original --authorize-training
& $py -B scripts/dinov3.py ssl @original --authorize-training --resume
& $py -B scripts/dinov3.py linear @original --source-stage ssl --authorize-training
& $py -B scripts/dinov3.py evaluate @original --source-stage ssl --test-condition original --output "$runRoot/e1-on-original.json"

# Foreground
& $py -B scripts/dinov3.py ssl @foreground --authorize-training
& $py -B scripts/dinov3.py ssl @foreground --authorize-training --resume
& $py -B scripts/dinov3.py linear @foreground --source-stage ssl --authorize-training
& $py -B scripts/dinov3.py evaluate @foreground --source-stage ssl --test-condition original --output "$runRoot/e2-on-original.json"
& $py -B scripts/dinov3.py evaluate @foreground --source-stage ssl --test-condition foreground --output "$runRoot/e2-on-foreground.json"

# Optional subsequent Gram stage after SSL completes for the respective profile
& $py -B scripts/dinov3.py gram @original --authorize-training
& $py -B scripts/dinov3.py gram @foreground --authorize-training
```

Use `--resume` on `ssl`, `gram` or `linear` only when resuming that stage. SSL and Gram resume at the last committed optimizer update. Linear resumes at the last committed epoch. To probe a completed Gram stage, select `--source-stage gram` for both linear training and evaluation. The SSL and Gram probes each keep their own checkpoint tied to the selected teacher. For the S/16 fallback, use one copy of the recipe with `model.model_id` set to `dinov3_vits16` for both profiles and fresh run directories.

## DINOv3 backbone and objectives checkpoint (2026-12-10)

- **Phase and authorization** Dataset-independent implementation of the researcher's two DINOv3 profiles.
- **Completed** Scratch B/16 and S/16, patch-only axial RoPE, student and EMA teacher, DINO, iBOT, KoLeo and Gram objective functions.
- **Files** `src/models/dinov3.py`, `src/models/__init__.py` and `src/dinov3/ssl.py`.
- **Commands and measured results** Ran a synthetic Python forward, backward and AdamW update on CPU with `PYTHONPATH=src`. B/16 had 85,666,560 backbone parameters and S/16 had 21,599,616. Both produced 196 patch tokens for 224 × 224 and 42 for 96 × 112. DINO, iBOT and KoLeo were finite. Teacher gradients were absent.
- **Verification and limitations** Initial synthetic checkpoint. Full run integration, persistence and OSR evaluation were pending at this checkpoint.
- **Continuation and approval** Complete the native training path using the matched cohort and evaluation interfaces. Production sampling, cohort, evaluation policy and training budget require reviewed inputs.
- **Supporting files and Git** Base `c6541b7`. Implementation checkpoint subject “Implement scratch DINOv3 backbones and SSL objectives”.

Updated 2026-12-10 | Standard Hiera-Base (`hiera_base_224`) Classifier Interface | Implemented `src/models/hiera.py` via pinned `timm==1.0.31` (`61/61` tests OK, `7/7` Hiera tests OK; training & dataset-dependent evaluation NOT executed; external `ILSVRC2012_img_train.tar` background transfer in progress)

## Standard Hiera-Base (`hiera_base_224`) Classifier Implementation & Verification (2026-12-10)

- **Last updated date**: 2026-12-10
- **Current research phase**: Classifier architecture module integration & lightweight software verification (`hiera_base_224` interface added on top of `4f130c6`; external Phase 2C `ILSVRC2012_img_train.tar` background download ongoing independently; Phase 3 dataset construction and `E1`–`E5` training not started).
- **Approved tasks**: Implement the standard 2D Hiera-Base (`hiera_base_224`) image-classification wrapper in `src/models/` using installed `timm==1.0.31` (`pretrained=False`, dynamic positive integer `num_classes`, raw classification logits `[B, K]`, upstream pooled pre-classifier features `[B, 768]`, fixed `[B, 3, 224, 224]` input validation, all parameters `requires_grad=True`); add lightweight CPU acceptance tests (`tests/test_hiera.py`); document the architecture (`docs/models/HIERA.md`), status (`docs/PROJECT_STATUS.md`), and changelog (`docs/CHANGELOG.md`); execute lightweight unit/repository correctness checks without running training, dataset reconstruction, OSR scoring, or modifying frozen v1.2 methodology, experimental plan boundaries, preprocessing modules, or active download state; verify Git hygiene and synchronize to `origin/main`.
- **Completed implementation**:
  - Created [`src/models/__init__.py`](../src/models/__init__.py) and [`src/models/hiera.py`](../src/models/hiera.py) exposing `HIERA_MODEL_ID`, `HIERA_INPUT_SIZE`, `HIERA_FEATURE_DIM`, `validate_num_classes`, `HieraBase224Classifier`, and `build_hiera_base_224` using relative imports so both `src.models.*` (repo root) and `models.*` (`PYTHONPATH=src`) work without side effects on import.
  - Verified `timm.create_model("hiera_base_224", pretrained=False, num_classes=num_classes)` produces the upstream 4-stage Hiera-Base architecture (`depths=(2, 3, 16, 3)`, `dims=(96, 192, 384, 768)`, `heads=(1, 2, 4, 8)`, `24` blocks, `stage_ends=[1, 4, 20, 23]`, `Conv2d(3, 96, kernel_size=(7, 7), stride=(4, 4), padding=(3, 3))`, `q_pool=3`, `q_stride=(2, 2)`, `mask_unit_size=(8, 8)`, `ClNormMlpClassifierHead(pool_type='avg', input_fmt='NLC')`, `51,524,968` params at `K=1000`, all `requires_grad=True`).
  - Added black-box CPU acceptance tests in [`tests/test_hiera.py`](../tests/test_hiera.py) (7 test methods covering no import side effects / `pretrained=False` / CPU-only init, dual import-path compatibility, `num_classes` validation, architecture & parameter count, synthetic `[B, 3, 224, 224]` forward/feature shapes & raw logits without softmax, input validation, and single-step `cross_entropy` + `.backward()`, `state_dict`/`load_state_dict`, `.train()`/`.eval()`, and `.to("cpu")`).
  - Created [`docs/models/HIERA.md`](models/HIERA.md) documenting model ID, references, pinned versions, architecture specs, tensor shapes, initialization policy (including `head.fc` zero-init behavior and MAE pretraining considerations under `EXPERIMENT_PLAN.md` Control 6), usage examples, exact measured test results, fixed-resolution `[B, 3, 224, 224]` limitation, and explicit notice that training and dataset-dependent evaluation were not executed.
  - Preserved untouched: `src/vision.py` (HQ-SAM 2), `src/build.py`, `src/ablation.py`, `docs/IMPLEMENTATION_RECORD.md` (v1.2), `docs/EXPERIMENT_PLAN.md`, `configs/*`, `scripts/*`, `D:/OSR-Datasets/*`, and `..\test research\*`.
- **Files created or modified**:
  - `src/models/__init__.py` (new)
  - `src/models/hiera.py` (new)
  - `tests/test_hiera.py` (new)
  - `docs/models/HIERA.md` (new)
  - `docs/PROJECT_STATUS.md` (new top checkpoint prepended)
  - `docs/CHANGELOG.md` (new entry prepended)
- **Commands executed**:
  - `& "..\test research\.venv\Scripts\python.exe" -c "..."` (read-only inspection of `timm==1.0.31` `hiera_base_224` parameter count, `default_cfg`, `ClNormMlpClassifierHead`, internal stage/block specs, synthetic `[1, 3, 224, 224]` `.eval()` + `torch.inference_mode()` shapes, and step-1 gradient behavior)
  - `& "..\test research\.venv\Scripts\python.exe" -m unittest tests.test_hiera -v`
  - `$env:PYTHONPATH = 'src'; & "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v`
  - Read-only startup/state inspection: `git rev-parse --show-toplevel`, `git remote -v`, `git status -uall`, `git branch -vv`, `git log -n 10 --oneline`, `git fetch origin`, `Get-PSDrive D`, `Get-CimInstance Win32_Process`, `Test-Path "D:/OSR-Datasets/downloads/writer.lock"`, read `D:/OSR-Datasets/downloads/download_manifest.json`, and `git diff --check`.
- **Actual measured results**:
  - **Targeted Hiera acceptance tests**: `Ran 7 tests in 6.387s` — `OK` (exit `0`).
  - **Full repository test suite (`PYTHONPATH=src`)**: `Ran 61 tests in 147.378s` — `OK` (exit `0`; `7` Hiera tests + `54` existing repository tests).
  - **Model inspection (`timm==1.0.31`, `torch==2.10.0+cu128`, `torchvision==0.25.0+cu128`)**:
    - `hiera_base_224` at `K=1000`: `51,524,968` total parameters (`50,755,968` backbone + head norm, plus `769 * K` in `head.fc`), all `requires_grad=True`.
    - Synthetic `[1, 3, 224, 224]` in `.eval()` + `torch.inference_mode()`: `forward(x)` -> `(1, 1000)` `torch.float32` finite raw logits (`max_abs=0.0` at fresh `head.fc` zero-init), `forward_features(x)` -> `(1, 49, 768)` `torch.float32` finite, `forward_pooled_features(x)` -> `(1, 768)` `torch.float32` finite, `forward_with_features(x)` matches both identically (`True`, `True`).
  - **Training / dataset-dependent evaluation**: **NOT EXECUTED** (no training loops, synthetic overfitting, profiling, OSR scoring, ablation runs, or dataset reconstruction executed).
  - **External disk & ongoing acquisition snapshot (read-only observation)**: `D:` `28.57 GB` used / `902.92 GB` free; `D:/OSR-Datasets/downloads/writer.lock` present with active external `scripts/download_torrent.py` transfer for `ILSVRC2012_img_train.tar` (`download_manifest.json` `status: "downloading"`, `4,882/70,524` pieces, `10,238,296,064 / 147,897,477,120` B verified as of `2026-12-10T10:41:40Z`; preserved untouched).
- **Software verification status**: Passed (`tests.test_hiera` `7/7` OK in `6.387s`, full suite `61/61` OK in `147.378s`, `git diff --check` clean; training and dataset-dependent evaluation not executed).
- **Known errors and limitations**:
  - `HieraBase224Classifier` strictly accepts preprocessed floating-point `[B, 3, 224, 224]` RGB tensors (`B >= 1`); no image preprocessing/resizing or variable-resolution support is included.
  - Model training, OSR scoring, and dataset-dependent evaluation have not been executed.
  - Carried-over dataset blockers: `ILSVRC2012_img_train.tar` transfer is still in progress externally; `D:\osr_phase1.yaml` and `configs/production.yaml` await completion and Phase 2D `--finalize`; four experimental design items in `docs/EXPERIMENT_PLAN.md` (`synthetic noise distribution`, `sampling policy`, `evaluation transformations`, `sample-matching strategy`) remain pending final methodological review.
- **Pending implementation tasks**:
  1. Allow the external `ILSVRC2012_img_train.tar` download (`4,882/70,524` pieces at check time) to complete and pass verification (`download_torrent.py verify` + `download_imagenet.py verify`).
  2. Complete Phase 2D `--finalize` and Phase 3 permanent dataset construction (`ImageNet-BBox` and `ImageNet-Instance-Foreground`) per `docs/DOWNLOADS.md` and `docs/IMPLEMENTATION_RECORD.md`.
  3. Finalize the four pending methodological review items in `docs/EXPERIMENT_PLAN.md` (and Control 6 initialization / MAE pretraining approval) before implementing `E1`–`E5` training, OSR scoring, or evaluation pipelines.
- **Research decisions requiring approval**:
  - Whether future `hiera_base_224` experiments under `EXPERIMENT_PLAN.md` Control 6 use scratch `pretrained=False` initialization or an approved pretrained policy (noting `timm`'s `mae_in1k_ft_in1k` tag is ImageNet-1K exposed and remains unused under `pretrained=False`).
  - The four existing pending methodological review items in `docs/EXPERIMENT_PLAN.md` (`synthetic noise distribution`, `sampling policy`, `evaluation transformations`, `sample-matching strategy`).
- **Paths to supporting files**: `src/models/__init__.py`, `src/models/hiera.py`, `tests/test_hiera.py`, `docs/models/HIERA.md`, `docs/AGENT_WORKFLOW.md`, `docs/IMPLEMENTATION_RECORD.md`, `docs/EXPERIMENT_PLAN.md`, `docs/CHANGELOG.md`, `requirements.txt`.
- **Relevant Git commit identifiers**: Base `4f130c6e7a0ca13ba2602cca9bf36b56cd9ceeea` (`origin/main`); Hiera-Base implementation, acceptance tests, and documentation commit follows gate verification.

## 2026-12-10 · Standard ViT pre-dataset handoff

- **Last updated date** — 2026-12-10.
- **Current research phase** — Dataset-independent implementation complete and verified. Production training awaits data and approval.
- **Approved tasks** — Synthetic software and resource verification, safe canonical feature-branch handoff and documentation.
- **Completed implementation** — Guarded paired scratch workflow, resume, calibration, four-cell evaluation, semantic and background probes, experiment records, and reporting. The fixed 224 × 224 model remains the reference for future bucket work.
- **Files created or modified** — [Verification report](STANDARD_VIT_VERIFICATION_REPORT.md), [future commands](STANDARD_VIT_TRAINING_PROTOCOL.md), and this status.
- **Commands executed** — With `PYTHONPATH=src`, `python -B -m unittest discover -s tests -v`. Also ran focused ViT and main's Hiera tests, data-free validation, read-only archive/status checks, and a Git merge preview.
- **Actual measured results** — 71/71 passed in 127.570 s, exit 0. ViT 17/17 in 6.521 s. Hiera on main 7/7 in 5.935 s. Via `validate-data`, live preflight stopped at missing final inventory, exit 2, without a verification receipt. Both production evaluation summaries had zero observed paired results.
- **Software verification status** — Standard ViT branch verification complete. Main's only concurrent scope is Hiera code, tests and documentation. Integration review found content conflicts in `docs/PROJECT_STATUS.md` and `docs/CHANGELOG.md`.
- **Known errors and limitations** — Discovery with an unset `PYTHONPATH` failed to import the existing ablation module. All results above use the repository's documented environment. The training tar was downloading at 5,994/70,524 verified pieces and 12,570,329,088/147,897,477,120 verified bytes. Partial logical length was 12,578,717,696 bytes. Downloader Python PIDs were 32336 and 35008 with the writer lock unavailable for exclusive read. D: reported 967,189,266,432 free bytes. Validation was complete at 6,744,924,160 bytes and 3,217 pieces. These were read-only observations.
- **Pending implementation tasks** — Finalize source inventory, build and audit foreground data, verify the paired cohort on disk, and perform approved production-scale resource and loader checks. No ImageNet training metrics are available.
- **Research decisions requiring approval** — Known/unknown WNID split, matched cohort, annotation-exposure and exclusion policy, shared recipe and transform, calibration target, resource feasibility and separate training authorization.
- **Paths to supporting files** — [Production command and approval contract](STANDARD_VIT_TRAINING_PROTOCOL.md), [test and resource verification](STANDARD_VIT_VERIFICATION_REPORT.md), [acquisition](DOWNLOADS.md).
- **Relevant Git commit identifiers** — Reviewed start `25e66d3`, recovery `b32236c`, tested implementation `8fe9ce450e0919722d63ebebc1e9384683c35ee8`, and main `c6541b7a1e19d0152606dbb1ede1690132991db6`.

## 2026-12-10 · Guarded standard ViT integration

- **Last updated date** — 2026-12-10.
- **Current research phase** — Dataset-independent integration and full regression verification. Production remains blocked.
- **Approved tasks** — Finish the scratch ViT pair, evidence gating, evaluation, diagnostics, and resource and registry interfaces using synthetic fixtures.
- **Completed implementation** — Connect readiness, initial-state verification, paired runs and resume, calibrated four-cell OSR evaluation, CLS feature analysis, native-mask diagnostics, and observable run registries.
- **Files created or modified** — Standard ViT modules and tests, the recipe template, CLI, verification report and training protocol.
- **Commands executed** — Focused unittest discovery, data-free CLI and package validation, synthetic `assess-resources`, read-only `check_ablation.py`, and the direct ViT CLS adapter check.
- **Actual measured results** — 17 focused tests passed in 6.521 s. Native BF16 micro-batches 1, 2 and 4 had 2.028, 2.030 and 2.110 GB peak reserved CUDA memory. Seven stored instances from five sources passed read-only replay.
- **Software verification status** — Both primary profiles, interrupted resume, four evaluation cells, matched thresholds, synthetic provenance checks, and feature and background fixtures passed. Full suite verification follows.
- **Known errors and limitations** — Timing uses generated device-resident images. The production-sized dataset, fallback artifact, dynamic resolution and real throughput remain unverified.
- **Pending implementation tasks** — Finish full regression and branch integration checks. Finalize and verify production inputs before a later training launch.
- **Research decisions requiring approval** — Class split, cohort, annotation disposition, training and input recipe, calibration target and production resource budget.
- **Paths to supporting files** — [Training protocol](STANDARD_VIT_TRAINING_PROTOCOL.md), [verification report](STANDARD_VIT_VERIFICATION_REPORT.md) and [resource data](standard-vit-resources.json).
- **Relevant Git commit identifiers** — Reviewed baseline `25e66d3`, recovery audit `b32236c`, fetched main `c6541b7`.

## 2026-12-10 · Recovered Standard ViT draft record

- **Last updated date** — 2026-12-10.
- **Current research phase** — Recovered pre-dataset CLI draft. See the later milestones for the readiness audit and current verification.
- **Approved tasks** — Deliver the canonical scratch ViT pair, shared input and recovery code, calibrated OSR and semantic diagnostics, and conditional transfer configuration.
- **Completed implementation** — Added the guarded CLI, production evidence checks, paired run registry, known-only validation, four cross-condition evaluation cells and trial summaries. Adapted the archived experiment's cohort, score, metric, seed, checkpoint and diagnostic utilities. The active trainer uses the standard timm model and one known-class CE forward.
- **Files created or modified** — `scripts/standard_vit.py`, `src/standard_vit/`, `configs/standard_vit.json`, `tests/test_standard_vit.py` and the linked reports.
- **Commands executed** — Full CUDA model smoke, fixture and regression suites, data-free config validation, unauthorized CLI guard, SHA-256 initial-state verification, read-only stored geometry check, package check and Git sync checks.
- **Actual measured results** — 85,800,963 trainable parameters for three synthetic known classes and 1,844,385,792 peak allocated CUDA bytes. Representative patch, CLS, position, early/middle/late encoder, normalization and head parameters updated. The training archive recorded 4,274 of 70,524 pieces, 8,963,227,648 of 147,897,477,120 verified bytes, and the same byte count in the partial. The validation archive remained complete at 6,744,924,160 bytes, 3,217 pieces, and SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`. The active downloader and its lock file were observed, and D: had 970,780,139,520 bytes free.
- **Software verification status** — The recovered report recorded 67 passes in 157.519 s before the current readiness work. All seven stored preprocessing instances passed read-only checks. The synthetic CLI exercised both profiles and all four evaluation combinations. `pip check` passed.
- **Known errors and limitations** — Production throughput, memory at the planned batch size, checkpoint behavior on real data, and all OSR outcomes remain unmeasured. The fallback artifact was checked through model metadata and tested with synthetic tensors. Its weights were not acquired. Unannotated unknowns may appear in original images.
- **Pending implementation tasks** — Complete and verify the ImageNet training archive, finalize canonical inventory and foreground preparation, approve grouped cohort and WNID split, verify real data, and assess the paired pilot on known validation data after authorization.
- **Research decisions requiring approval** — Shared transform and validation condition, normalization and flip policy, exclusion/disposition for flagged sources, calibration target, production batch size, precision, update count, warmup, optimizer settings and convergence criteria. The supplied starting points of LR 5e-4 at effective batch 512, weight decay 0.05, approximately 5% warmup and a possible 300-epoch reference are provisional and inactive.
- **Paths to supporting files** — [Training and evaluation commands](STANDARD_VIT_TRAINING_PROTOCOL.md), [software and smoke verification](STANDARD_VIT_VERIFICATION_REPORT.md), [measured smoke JSON](standard-vit-smoke.json), [approved scope](EXPERIMENT_PLAN.md).
- **Relevant Git commit identifiers** — Canonical base `4f130c6`. Verified milestones `31d5410`, `63bc2fb`, and `25e66d3`. Archived [ViPER evidence at 9a573ef](https://github.com/aashutoshraj521/test-research/commit/9a573efbf884c89479a44ca3ac391e49381cf598).

## 2026-12-10 · Verified training, resume and paired data contracts

- **Last updated date** — 2026-12-10.
- **Current research phase** — Dataset-independent optimization, checkpointing and cohort verification.
- **Approved tasks** — Implement the shared scratch trainer, resume behavior and paired original/foreground data adapter.
- **Completed implementation** — Added hard-label CE, AdamW, warmup/cosine scheduling, exact sample-weighted gradient accumulation, AMP options, epoch checkpoint digests, matched data and OSR metrics.
- **Files created or modified** — `configs/standard_vit.json`, `src/standard_vit/{config,data,engine,metrics,model}.py`, `tests/test_standard_vit.py` and this milestone documentation.
- **Commands executed** — `python -B -m unittest discover -s tests -p test_standard_vit.py -v` and Git diff/synchronization checks.
- **Actual measured results** — 10 tests passed in 2.417 s. The partially filled accumulation matched the equivalent concatenated batches. Resume reproduced loss and final tensors exactly and rejected a modified checkpoint.
- **Software verification status** — Temporary Parquet/image/XML fixtures covered paired identity, leakage, missing files and annotated unknown exposure. MLS/MSP/energy orientation and tied AUROC passed.
- **Known errors and limitations** — The first fixture used JPEG colors that quantized to identical bytes and triggered duplicate protection. Distinct fixture colors corrected the fixture.
- **Pending implementation tasks** — Connect the guarded CLI, semantic diagnosis and production evidence validation. Run the complete test suite.
- **Research decisions requiring approval** — Production cohort, shared recipe, calibration and resource assessment.
- **Paths to supporting files** — [Verification report](STANDARD_VIT_VERIFICATION_REPORT.md) and [test suite](../tests/test_standard_vit.py).
- **Relevant Git commit identifiers** — Architecture checkpoint `63bc2fb`.

## 2026-12-10 · Verified fully trainable ViT and paired initialization

- **Last updated date** — 2026-12-10.
- **Current research phase** — Model implementation and synthetic verification.
- **Approved tasks** — Implement timm ViT-B/16 and paired random initialization in the canonical repository.
- **Completed implementation** — Added standard model, canonical seed derivation, atomic initial-state creation/restoration, conditional local backbone loader and full architecture smoke.
- **Files created or modified** — `src/standard_vit/`, this record, [implementation record](IMPLEMENTATION_RECORD.md), [change log](CHANGELOG.md) and [verification report](STANDARD_VIT_VERIFICATION_REPORT.md).
- **Commands executed** — `standard_vit.smoke.run(..., torch.device("cuda"))` using the pinned Python environment, and Git diff and synchronization checks.
- **Actual measured results** — 85,800,963 trainable parameters for three synthetic known classes. All parameters received finite gradients. Representative encoder and head parameters changed after one update. Peak allocated GPU bytes were 1,844,385,792.
- **Software verification status** — Full-size BF16 smoke passed. Both conditions restored the same initial tensors, and a second trial seed differed.
- **Known errors and limitations** — The fallback loader has no production checkpoint, and synthetic results measure software and resources only.
- **Pending implementation tasks** — Integrate matched cohort validation, full training and resume, OSR scores and semantic evaluation.
- **Research decisions requiring approval** — Production cohort, WNID split, shared resize and normalization, optimizer settings, validation and resource policy.
- **Paths to supporting files** — [Verification report](STANDARD_VIT_VERIFICATION_REPORT.md) and [smoke evidence](standard-vit-smoke.json).
- **Relevant Git commit identifiers** — Authorization milestone `31d5410`.

## 2026-12-10 · Standard ViT authorization and branch

- **Last updated date** — 2026-12-10.
- **Current research phase** — Dataset-independent standard ViT implementation.
- **Approved tasks** — Canonical branch implementation for two matched scratch conditions, synthetic verification and incremental GitHub pushes.
- **Completed implementation** — Established the canonical feature worktree and recorded the active experiment scope.
- **Files created or modified** — `docs/EXPERIMENT_PLAN.md`, `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md`.
- **Commands executed** — Git status, branch, fetch, remote and worktree checks, process/GPU inspection and read-only archive manifest checks.
- **Actual measured results** — ImageNet training manifest recorded 4,154 of 70,524 pieces and 8,711,569,408 of 147,897,477,120 verified bytes. Partial file length was 8,717,860,864 bytes. Validation remained complete at 6,744,924,160 bytes and 3,217 pieces. D: had 971,048,574,976 bytes free. The RTX 4000 Ada reported 19,185 of 20,475 MiB free at 0% utilization.
- **Software verification status** — Canonical base matched `origin/main`. The experimental ViPER branch matched its published SHA. This checkpoint records authorization and scope.
- **Known errors and limitations** — Training archive and downstream dataset preparation remain incomplete.
- **Pending implementation tasks** — Build and test the scratch model, matched data adapter, optimization, recovery and OSR evaluation.
- **Research decisions requiring approval** — Production WNID split, exposure and exclusion policy, shared input transforms, validation calibration, and training recipe.
- **Paths to supporting files** — [Approved experiment plan](EXPERIMENT_PLAN.md), [preprocessing record](IMPLEMENTATION_RECORD.md), [acquisition](DOWNLOADS.md).
- **Relevant Git commit identifiers** — Base `4f130c6e7a0ca13ba2602cca9bf36b56cd9ceeea`. Archived [ViPER branch at 9a573ef](https://github.com/aashutoshraj521/test-research/commit/9a573efbf884c89479a44ca3ac391e49381cf598).

Updated 2026-12-09 | Phase 2 Recovery Audit & Permanent Workflow | Read-only Phase 2 audit complete (`50/50` tests OK, validation archive verified, `ILSVRC2012_img_train.tar` `0/70,524` pieces awaiting standalone launch); permanent workflow and 5-condition experimental plan recorded

## Phase 2 Recovery Audit, Permanent Agent Workflow, & Experimental Plan (2026-12-09)

- **Last updated date**: 2026-12-09
- **Current research phase**: Phase 2 — Session recovery audit, permanent workflow formalization, and approved experimental plan documentation (Phase 2C Checkpoint 3 verified; stopped cleanly ahead of standalone `ILSVRC2012_img_train.tar` execution, Phase 2D `--finalize`, Phase 3 dataset construction, and `E1`–`E5` training).
- **Approved tasks**: Perform read-only session recovery and Phase 2 audit across commits `1e7ca10`, `e28567b`, and `c48bb88` without modifying recovered code, configs, or tests and without starting/resuming downloads, dataset construction, training, or ablations; execute read-only test suite, archive verifiers, disk/process checks, and baseline immutability checks; record `docs/RECOVERY_AUDIT.md`, `docs/AGENT_WORKFLOW.md`, `docs/EXPERIMENT_PLAN.md`, and concise `AGENTS.md` entry point; update `docs/PROJECT_STATUS.md` and `docs/CHANGELOG.md`; verify hygiene and synchronize verified documentation to GitHub.
- **Completed implementation**:
  - Executed full read-only Phase 2 verification and session recovery audit grounded in `c48bb88` (`origin/main`), `D:\OSR-Datasets\downloads\`, `D:\OSR-Datasets\inventory\`, and `..\test research\data\`.
  - Created [`docs/AGENT_WORKFLOW.md`](AGENT_WORKFLOW.md) consolidating all 20 approved operational workflow topics and the 9-file Documentation Separation Matrix without duplicating frozen methodology or experimental matrices.
  - Updated [`AGENTS.md`](../AGENTS.md) to a concise entry point featuring agent role, repository identity (`osr-research` vs `test-research`), 11-step mandatory startup procedure (including GitHub-unavailable fallback and continuous no-session-history adherence), documentation index, instruction precedence, mandatory compliance, and 2026-12-08 CLS-LOC authorization reference.
  - Created [`docs/EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) recording the approved 5-condition preprocessing design (`E1`–`E5` per selected architecture), replacement-only rule, primary hypothesis, 6 intended comparisons, 10 controlled variables, padding-geometry/capacity note, diagnostic inference allowance, dataset provenance preservation, and 4 explicitly pending-review items (without implementing or training any condition).
  - Created [`docs/RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md) assigning one of the 6 allowed status labels to every Phase 2 and recent-session task, presenting the 4-way byte/allocation/verified-bytes/full-verification table, recording all measured test/archive/disk/process outputs, confirming v1.2 methodology and historical output immutability, and logging observed code/config limitations without modifying recovered code.
- **Files created or modified**:
  - `AGENTS.md` (updated concise entry point)
  - `docs/AGENT_WORKFLOW.md` (new)
  - `docs/EXPERIMENT_PLAN.md` (new)
  - `docs/RECOVERY_AUDIT.md` (new)
  - `docs/PROJECT_STATUS.md` (new top checkpoint prepended)
  - `docs/CHANGELOG.md` (new entry prepended)
  - Unmodified by policy: `docs/IMPLEMENTATION_RECORD.md` (v1.2, `4068fab`), `docs/smoke/*` (`6fa8be1`), `docs/storage/*` (`4c94b56`/`fe0d36e`), `src/*`, `scripts/*`, `configs/*`, `tests/*`, `docs/DOWNLOADS.md`, `docs/DATASET_CARD.md`, `D:\OSR-Datasets\*`, `..\test research\*`.
- **Commands executed**:
  - `& "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v`
  - `& "..\test research\.venv\Scripts\python.exe" scripts/download_torrent.py status` and `scripts/download_imagenet.py status`
  - `& "..\test research\.venv\Scripts\python.exe" scripts/inventory_inputs.py --verify-validation-archive D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`
  - `& "..\test research\.venv\Scripts\python.exe" scripts/download_torrent.py verify --plan configs/images.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_val.tar-5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5.torrent --expected-info-hash 5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5`
  - `& "..\test research\.venv\Scripts\python.exe" scripts/download_torrent.py verify --plan configs/annotations.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent --expected-info-hash 28202f4f8dde5c9b26d406f5522f8763713e605b`
  - Read-only Python checks for `ILSVRC2012_devkit_t12.tar.gz` (MD5/SHA-256/`tarfile`), `ILSVRC2012_img_train.tar.torrent.part` (`GetCompressedFileSizeW`), `*.torrent_state.json` bitmasks, `..\test research\data\ILSVRC2012_img_val.tar`, `Get-PSDrive D`, `Get-CimInstance Win32_Process`, `git log`, `git status -uall`, `git diff --check`.
- **Actual measured results**:
  - **Unit & integration tests**: `Ran 50 tests in 116.616s` — `OK` (exit `0`).
  - **Verified completed resources (`D:\OSR-Datasets\downloads\completed\`)**:
    - `ILSVRC2012_devkit_t12.tar.gz`: `2,568,145` B, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`, `18` tar members (`15` files, `3` dirs, `0` unsafe).
    - `ILSVRC2012_bbox_train_v2.tar.gz`: `20,861,852` B, MD5 `9271167e2176350e65cfe4e546f14b17`, SHA-256 `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7`, `637/637` pieces verified (`download_torrent.py verify` exit `0`).
    - `ILSVRC2012_img_val.tar`: `6,744,924,160` B, MD5 `29b22e2961454d5413ddabcf34fc5622`, SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`, `3,217/3,217` pieces verified, `50,000` tar members, `50,000` unique IDs, `50,000/50,000` JPEGs decoded (`0` warnings, `0` failures).
  - **Incomplete resource (`ILSVRC2012_img_train.tar`)**: `status: "initialized"`, `0/70,524` pieces, `0` verified bytes downloaded, `0` B actual size / `0` B NTFS allocation on `ILSVRC2012_img_train.tar.torrent.part` (`147,897,477,120` B expected).
  - **Disk, process, & baseline state**: `D:` free `979,774,304,256` B (`979.77 GB` / `912.49 GiB`), Used `20,412,006,400` B; **0** active Python processes; `writer.lock` `0` B (unlocked); `..\test research\data\ILSVRC2012_img_val.tar` (`6,744,924,160` B, `2026-12-04T04:45:07Z`) and `docs/IMPLEMENTATION_RECORD.md` (`4068fab`) untouched.
- **Software verification status**: Passed (`50/50` unit/integration tests, read-only archive verifiers, `status` checks, and `git diff --check` all exited `0`; global `download_imagenet.py verify` intentionally not executed while `ILSVRC2012_img_train.tar` is `"initialized"`, as documented in `docs/RECOVERY_AUDIT.md`).
- **Known errors and limitations**:
  - `download_imagenet.py verify` (and `download_torrent.py verify` without `--torrent`) enforces `status == "complete"` across all manifest entries and therefore fails with `Unsafe("Incomplete resource")` while `ILSVRC2012_img_train.tar` is `"initialized"`.
  - `D:\osr_phase1.yaml` and `configs/production.yaml` still point `validation_archive` to `../test research/data/ILSVRC2012_img_val.tar` and `verified_inventory: null` pending Phase 2D `--finalize`.
  - Runner job-object containment terminates detached `Start-Process` downloads (`PID 8580`, leaving `train_20261209-132859.{out,err}` at `0` B); researcher must run `ILSVRC2012_img_train.tar` in an independent PowerShell terminal.
  - Four experimental design items in `docs/EXPERIMENT_PLAN.md` (`synthetic noise distribution`, `sampling policy`, `evaluation transformations`, `sample-matching strategy`) are pending final methodological review.
- **Pending implementation tasks**:
  1. Complete `ILSVRC2012_img_train.tar` (`147,897,477,120` B, MD5 `1d675b47d978889d74fa0da5fadfb00e`) in an independent PowerShell terminal using the commands in `docs/DOWNLOADS.md` and verify via `download_torrent.py verify` + `download_imagenet.py verify`.
  2. Update `D:/osr_phase1.yaml` (`validation_archive: D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`, `train_archive: D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_train.tar`, `train_expected_xml: 544546`, `validation_expected_xml: 50000`) and run `scripts/inventory_inputs.py --config D:/osr_phase1.yaml --finalize`.
  3. Set `verified_inventory: D:/OSR-Datasets/inventory/verified.json` and execute Phase 3 (`src/build.py --config D:/osr_phase1.yaml --smoke`, `scripts/regression.py`, full production `ImageNet-BBox` + `ImageNet-Instance-Foreground` construction, and final audit).
  4. Finalize the four pending methodological review items in `docs/EXPERIMENT_PLAN.md` ahead of any `E1`–`E5` training implementation.
- **Research decisions requiring approval**: Four downstream training/evaluation items in `docs/EXPERIMENT_PLAN.md` (`synthetic noise distribution`, `sampling policy`, `evaluation transformations`, `sample-matching strategy`) remain pending ChatGPT methodological review and researcher approval; scientific preprocessing methodology v1.2 (`C2 + D_adapt`) is unchanged.
- **Paths to supporting files**: `AGENTS.md`, `docs/AGENT_WORKFLOW.md`, `docs/IMPLEMENTATION_RECORD.md`, `docs/EXPERIMENT_PLAN.md`, `docs/RECOVERY_AUDIT.md`, `docs/DOWNLOADS.md`, `docs/DATASET_CARD.md`, `docs/CHANGELOG.md`, `configs/images.plan.json`, `D:/OSR-Datasets/downloads/download_manifest.json`.
- **Relevant Git commit identifiers**: Audited Phase 2C baseline `c48bb88` (`1e7ca10`, `e28567b`, `c48bb88`); initial recovery/workflow/plan sync at `98a2660` (line-reference & wording verification refinement committed immediately following this update).

## Phase 2C Checkpoint 3 — Standalone Training Archive Handoff (`ILSVRC2012_img_train.tar`) & Clean Phase 2C Stop

- **Last updated date**: 2026-12-09
- **Current research phase**: Phase 2C — Image acquisition preparation, validation archive verification, and standalone training transfer launch (Checkpoint 3 / Phase 2C complete; stopped immediately at standalone training handoff).
- **Approved tasks**: Attempt detached standalone `Start-Process` launch for `ILSVRC2012_img_train.tar` (`147,897,477,120` B, info hash `a306397ccf9c2ead27155983c254227c0fd938e2`); persist clean initialized manifest state via lock-protected `scripts/download_torrent.py init` when job-object containment terminates detached processes on runner shell exit; record exact researcher-controlled standalone PowerShell launch/status/stop/recheck/resume/verify commands and remaining `D:` capacity; push Phase 2C Checkpoint 3 and stop immediately without waiting for the 147.90 GB download to finish or running downstream dataset construction.
- **Completed implementation**:
  - Attempted detached `Start-Process` for `ILSVRC2012_img_train.tar` (`PID 8580`, logs `D:/OSR-Datasets/downloads/logs/train_20261209-132859.{out,err}`): confirmed `HAS_EXITED=False` within the subshell, probed trackers (`academictorrents.com` HTTPS reachable; `tracker.opentrackr.org` UDP `complete: 7, incomplete: 1`), and created initial `0`-byte `ILSVRC2012_img_train.tar.torrent.part`; observed process termination upon runner shell exit due to job-object containment (matching Phase 1 findings).
  - Executed lock-protected `scripts/download_torrent.py init --plan configs/images.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent --expected-info-hash a306397ccf9c2ead27155983c254227c0fd938e2` (exit `0`), cleanly registering `ILSVRC2012_img_train.tar` in `D:/OSR-Datasets/downloads/download_manifest.json` and `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_train.tar.torrent_state.json` (`status: "initialized"`, `writer.lock` free, zero active downloaders).
  - Documented exact standalone PowerShell terminal execution, monitoring (`status`), cooperative `stop`, `recheck`, resume, and post-completion `verify` commands in `docs/DOWNLOADS.md` and `docs/PROJECT_STATUS.md`.
  - Confirmed Phase 2C stop boundary: `ILSVRC2012_img_train.tar` transfer not awaited or verified; no archive extraction, `inventory_inputs.py --finalize`, `src/build.py`, foreground extraction, segmentation, classifier training, or OSR evaluation executed; `..\test research\data\ILSVRC2012_img_val.tar` untouched.
- **Files created or modified**:
  - `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`
  - External outputs (outside Git): `D:/OSR-Datasets/downloads/download_manifest.json`, `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_train.tar.torrent_state.json`, `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_train.tar.torrent.part` (`0` B), `D:/OSR-Datasets/downloads/logs/train_20261209-132859.{out,err}`.
- **Commands executed**:
  - Detached `Start-Process` attempt (`PID 8580`) for `scripts/download_torrent.py start` on `ILSVRC2012_img_train.tar`
  - `& "..\test research\.venv\Scripts\python.exe" scripts/download_torrent.py init --plan configs/images.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent --expected-info-hash a306397ccf9c2ead27155983c254227c0fd938e2`
  - `git diff --check`, `git status --short`, `git commit`, `git push origin main`, `git rev-parse HEAD` / `origin/main`
- **Actual measured results**:
  - **`ILSVRC2012_img_train.tar` manifest/state registration**: `status: "initialized"`, `verified_pieces: 0/70524`, `current_bytes: 0`, `expected_bytes: 147,897,477,120`, `piece_length: 2,097,152`, `acquisition_method: "torrent_webseed"`, `torrent_info_hash: "a306397ccf9c2ead27155983c254227c0fd938e2"`, `webseed_hosts: ["archive.org"]`, `last_error: null`, `writer.lock` free, zero active downloaders.
  - **Standalone researcher launch & control commands (run in an independent PowerShell terminal)**:
    - Launch / resume: `& '../test research/.venv/Scripts/python.exe' -u scripts/download_torrent.py start --plan configs/images.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent --expected-info-hash a306397ccf9c2ead27155983c254227c0fd938e2 1> "D:/OSR-Datasets/downloads/logs/train-$((Get-Date -Format yyyyMMdd-HHmmss)).out" 2> "D:/OSR-Datasets/downloads/logs/train-$((Get-Date -Format yyyyMMdd-HHmmss)).err"`
    - Monitor (lock-free): `& '../test research/.venv/Scripts/python.exe' scripts/download_torrent.py status`
    - Cooperative stop: `& '../test research/.venv/Scripts/python.exe' scripts/download_torrent.py stop`
    - Recheck partial pieces: `& '../test research/.venv/Scripts/python.exe' scripts/download_torrent.py recheck --plan configs/images.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent --expected-info-hash a306397ccf9c2ead27155983c254227c0fd938e2`
    - Verify (only after completion): `& '../test research/.venv/Scripts/python.exe' scripts/download_torrent.py verify --plan configs/images.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent --expected-info-hash a306397ccf9c2ead27155983c254227c0fd938e2` and `& '../test research/.venv/Scripts/python.exe' scripts/download_imagenet.py verify`
  - **Remaining `D:` capacity**: `979,774,304,256` bytes (`979.77 GB` / `912.49 GiB`).
- **Software verification status**: Passed (`download_torrent.py init` exited `0`; `git diff --check` clean; Checkpoint 1 `1e7ca10` verified `50/50` unit/integration tests and Checkpoint 2 `e28567b` verified `ILSVRC2012_img_val.tar` `50,000/50,000` JPEGs with zero code/config/test changes since).
- **Known errors and limitations**: Runner shell job-object containment terminates detached `Start-Process` children (`PID 8580`) when the runner session exits; therefore, the researcher executes the `147.90 GB` `ILSVRC2012_img_train.tar` transfer in an independent PowerShell terminal using the documented command above (persisting state safely in `download_manifest.json` and `ILSVRC2012_img_train.tar.torrent_state.json`). Existing `..\test research\data\ILSVRC2012_img_val.tar` remains damaged and untouched.
- **Pending implementation tasks**:
  1. Complete `ILSVRC2012_img_train.tar` (`147,897,477,120` B, MD5 `1d675b47d978889d74fa0da5fadfb00e`) in a standalone PowerShell terminal and verify via `download_torrent.py verify` + `download_imagenet.py verify`.
  2. Set `validation_archive: D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar` and `train_archive: D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_train.tar` (plus `train_expected_xml: 544546`, `validation_expected_xml: 50000`) in `D:/osr_phase1.yaml`, then run `scripts/inventory_inputs.py --config D:/osr_phase1.yaml --finalize`.
  3. Set `verified_inventory: D:/OSR-Datasets/inventory/verified.json` and execute Phase 3 (`src/build.py --smoke`, `scripts/regression.py`, full `src/build.py --config D:/osr_phase1.yaml` production construction, and final audit).
- **Research decisions requiring approval**: None (all required ILSVRC2012 CLS-LOC inputs authorized on 2026-12-08; scientific methodology v1.2 unchanged).
- **Paths to supporting files**: `configs/images.plan.json`, `docs/DOWNLOADS.md`, `D:/OSR-Datasets/downloads/download_manifest.json`, `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_train.tar.torrent_state.json`, `D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`.
- **Relevant Git commit identifiers**: Checkpoint 1 at `1e7ca10`, Checkpoint 2 at `e28567b` (Phase 2C Checkpoint 3 commit created immediately following this status update).

## Phase 2C Checkpoint 2 — Validation Archive (`ILSVRC2012_img_val.tar`) Acquisition & Full Verification

- **Last updated date**: 2026-12-09
- **Current research phase**: Phase 2C — Image acquisition preparation, validation archive verification, and standalone training transfer launch (Checkpoint 2 complete; standalone `ILSVRC2012_img_train.tar` launch next).
- **Approved tasks**: Resume `ILSVRC2012_img_val.tar` from R3's verified partial (`1/3217` pieces, `2,097,152` B) via `scripts/download_torrent.py`; pass pre-promotion `verify_validation_archive()` (`6,744,924,160` B, MD5 `29b22e2961454d5413ddabcf34fc5622`, SHA-256 provenance, flat `r:` TAR structure, `50,000` unique IDs, Pillow `Image.verify()` + full RGB decode); promote atomically to `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`; run standalone `inventory_inputs.py --verify-validation-archive`, `download_torrent.py verify`, `download_imagenet.py verify`, and `status`; confirm damaged archive untouched; push Checkpoint 2 before R5 training launch.
- **Completed implementation**:
  - Resumed and completed `ILSVRC2012_img_val.tar` via `scripts/download_torrent.py` (`acquisition_method: torrent_peer_wire`, `3,217/3,217` pieces verified, `retry_count: 1`, `last_error: null`), passed pre-promotion `verify_validation_archive()`, atomically promoted `ILSVRC2012_img_val.tar.torrent.part` to `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`, and recorded `status: "complete"` in `D:/OSR-Datasets/downloads/download_manifest.json`.
  - Executed standalone `scripts/inventory_inputs.py --verify-validation-archive D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`, `scripts/download_torrent.py verify`, `scripts/download_imagenet.py verify`, and `status` checks ahead of any `ILSVRC2012_img_train.tar` initialization or launch.
  - Confirmed `ILSVRC2012_img_val.tar.torrent.part` was cleanly removed upon atomic promotion, `..\test research\data\ILSVRC2012_img_val.tar` remains untouched (`6,744,924,160` B, UTC `2026-12-04T04:45:07`), and `ILSVRC2012_img_train.tar` has not yet been initialized or started.
- **Files created or modified**:
  - `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`
  - External outputs (outside Git): `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar` (`6,744,924,160` B), `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_val.tar.torrent_state.json` (`3,217/3,217` pieces, `status: "complete"`), `D:/OSR-Datasets/downloads/download_manifest.json`.
- **Commands executed**:
  - `& "..\test research\.venv\Scripts\python.exe" scripts/inventory_inputs.py --verify-validation-archive D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`
  - `& "..\test research\.venv\Scripts\python.exe" scripts/download_torrent.py verify --plan configs/images.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_val.tar-5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5.torrent --expected-info-hash 5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5`
  - `& "..\test research\.venv\Scripts\python.exe" scripts/download_imagenet.py verify`
  - `& "..\test research\.venv\Scripts\python.exe" scripts/download_imagenet.py status` and `scripts/download_torrent.py status`
  - `Get-ChildItem "D:\OSR-Datasets\downloads\partial"`, `Get-Item "D:\OSR-Datasets\downloads\completed\ILSVRC2012_img_val.tar"`, `Get-Item "..\test research\data\ILSVRC2012_img_val.tar"`, `Get-PSDrive D`, and `git diff --check`
- **Actual measured results**:
  - **`ILSVRC2012_img_val.tar` (`inventory_inputs.py --verify-validation-archive`)**:
    - `filename`: `"ILSVRC2012_img_val.tar"`, `bytes`: `6,744,924,160` (exact match)
    - `md5`: `"29b22e2961454d5413ddabcf34fc5622"` (matches reference)
    - `sha256`: `"c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0"`
    - `tar_member_files`: `50,000`, `unique_ids`: `50,000` (`ILSVRC2012_val_00000001..00050000.JPEG`), `verified_jpeg_count`: `50,000`, `decoder_warning_count`: `0`, `decode_failures`: `[]`
  - **`download_torrent.py verify`**: Passed (`3,217/3,217` pieces @ `2,097,152` B, `acquisition_method: torrent_peer_wire`, `retry_count: 1`, SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`).
  - **`download_imagenet.py verify`**: All 3 completed manifest entries verified:
    - `ILSVRC2012_devkit_t12.tar.gz`: `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`
    - `ILSVRC2012_bbox_train_v2.tar.gz`: `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7`
    - `ILSVRC2012_img_val.tar`: `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`
  - **Disk & historical baseline integrity**: `D:` free space = `979,774,390,272` B (`979.77 GB` / `912.49 GiB`), `Used = 20,411,920,384` B; `..\test research\data\ILSVRC2012_img_val.tar` untouched (`6,744,924,160` B, UTC `2026-12-04T04:45:07`).
- **Software verification status**: Passed (`inventory_inputs.py --verify-validation-archive`, `download_torrent.py verify`, `download_imagenet.py verify`, `status`, and `git diff --check` all exited `0`; `50/50` unit/integration tests verified at Checkpoint 1 `1e7ca10` with zero code/config/test modifications since).
- **Known errors and limitations**: `ILSVRC2012_img_train.tar` (`147,897,477,120` B) has not yet been launched; official `image-net.org` endpoints remain timed out, so R5 will launch `ILSVRC2012_img_train.tar` via `scripts/download_torrent.py` (`archive.org` strict-TLS BEP-19 web-seed). Existing `..\test research\data\ILSVRC2012_img_val.tar` remains damaged and untouched.
- **Pending implementation tasks**:
  1. **R5 (`ILSVRC2012_img_train.tar` standalone launch)**: Launch `ILSVRC2012_img_train.tar` (`147,897,477,120` B, info hash `a306397ccf9c2ead27155983c254227c0fd938e2`) via standalone PowerShell process (or lock-protected `init` fallback), push Checkpoint 3, and stop Phase 2C immediately.
  2. **Post-Phase 2C (Phase 2D / 3)**: Complete & verify `ILSVRC2012_img_train.tar`, run `scripts/inventory_inputs.py --finalize`, smoke + regression, and production dataset construction.
- **Research decisions requiring approval**: None (all required ILSVRC2012 CLS-LOC inputs authorized on 2026-12-08; scientific methodology v1.2 unchanged).
- **Paths to supporting files**: `configs/images.plan.json`, `docs/DOWNLOADS.md`, `D:/OSR-Datasets/downloads/download_manifest.json`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`, `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_val.tar.torrent_state.json`.
- **Relevant Git commit identifiers**: Checkpoint 1 at `1e7ca10` (Phase 2C Checkpoint 2 commit created immediately following this status update).

## Phase 2C Checkpoint 1 — Image Acquisition Plan, Script Compatibility, R3 Multi-Provider Probes, & Live Recovery Verification

- **Last updated date**: 2026-12-08
- **Current research phase**: Phase 2C — Image acquisition preparation, validation archive verification, and standalone training transfer launch (Checkpoint 1 complete; full `ILSVRC2012_img_val.tar` acquisition next).
- **Approved tasks**: Create `configs/images.plan.json` (preserving `configs/annotations.plan.json`); harden `scripts/download_imagenet.py` and `scripts/download_torrent.py` for 6.74 GB validation and 147.90 GB training transfers with resource-specific allowlists, O(1) bitmask math, 16 MiB checkpoint batching, live `download_manifest.json` updates, `init`/`recheck` sync, Windows sharing-retry safety, and download-only BEP-3 peer-wire fallback (`allow_peer_wire`); add `verify_validation_archive()` in `src/storage.py` and `--verify-validation-archive` in `scripts/inventory_inputs.py`; add focused unit/integration tests (`tests/test_download.py`, `tests/test_phase2c_images.py`); execute R3 bounded official server probes, `.torrent` + BEP-19/BEP-3 inspection, live bounded `stop`/`status`/`recheck` recovery, and duplicate-writer lock verification; push Checkpoint 1 before full JPEG transfers.
- **Completed implementation**:
  - Created `configs/images.plan.json` covering `ILSVRC2012_img_train.tar` (`147,897,477,120` B, MD5 `1d675b47d978889d74fa0da5fadfb00e`, info hash `a306397ccf9c2ead27155983c254227c0fd938e2`, `allow_peer_wire: false`) and `ILSVRC2012_img_val.tar` (`6,744,924,160` B, MD5 `29b22e2961454d5413ddabcf34fc5622`, info hash `5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5`, `allow_peer_wire: true`, `expected_image_count: 50000`, `verify_jpegs: true`), with `expected_bytes == maximum_bytes`, `require_tls: true`, `require_range_resume: true`, `allow_small_whole: false`, resource-specific allowlists, and zero embedded credentials or query tokens. `configs/annotations.plan.json` preserved untouched.
  - Hardened `scripts/download_imagenet.py`: single-pass SHA-256+MD5 `digests()`, `r:`/`r:gz` tar validation, `CHECKPOINT_BYTES = 16 MiB` manifest batching with aligned `reconcile()`, resource-specific `allowed_hosts` / `allowed_redirect_hosts` with `urljoin` relative redirect resolution, Windows `PermissionError` retry on `save()`/`_read_json_retry()`, incomplete `torrent_webseed`/`torrent_peer_wire` guard in `run`, and pre-promotion `verify_jpegs` hook.
  - Hardened `scripts/download_torrent.py`: O(1) `verified_bytes_from_bitmask()`, 16 MiB batch/error/stop checkpointing, pre-tracker + live `download_manifest.json` persistence with 9-key `fixed` parity, `init` subcommand, `recheck` manifest sync, compact `status` output (omitting raw `bitmask`), wildcard `allowed_webseed_hosts`/`allowed_webseed_redirect_hosts`, pre-promotion `verify_jpegs` hook, and minimal stdlib-only download-only BEP-3 peer-wire fallback (`allow_peer_wire`, strict-TLS `academictorrents.com` + UDP tracker peer discovery, zero upload/choking/request serving, per-piece SHA-1 verification before write).
  - Implemented `verify_validation_archive()` in `src/storage.py` (O(1) streaming `r:` tar scan, single-pass MD5/SHA-256, flat layout `len(parts) == 1`, exact `50,000` unique `ILSVRC2012_val_00000001..00050000.JPEG` IDs, Pillow `Image.verify()` + `im.format == "JPEG"` + full RGB decode with zero silent drops and full `decode_failures` diagnostics) and exposed `--verify-validation-archive` in `scripts/inventory_inputs.py`.
  - Added focused tests in `tests/test_download.py` and `tests/test_phase2c_images.py` (64-bit offsets > 4 GiB, live manifest persistence, allowlists + relative redirects, `CHECKPOINT_BYTES` batching + `reconcile()`, `writer.lock` enforcement, BEP-3 download-only peer-wire recovery, `configs/images.plan.json` contract, and `verify_validation_archive` synthetic valid/corrupt/unsafe checks).
  - Executed R3 probes, acquired both `.torrent` files into `D:/OSR-Datasets/downloads/torrents/` (outside Git), verified bounded live recovery (`1/3217` pieces, `2,097,152` B) and live `writer.lock` enforcement (`D:/OSR-Datasets/downloads`), and confirmed `..\test research\data\ILSVRC2012_img_val.tar` (`6,744,924,160` B, UTC `2026-12-04T04:45:07`) remains untouched with zero active downloaders.
- **Files created or modified**:
  - `configs/images.plan.json` (new)
  - `scripts/download_imagenet.py`, `scripts/download_torrent.py`, `scripts/inventory_inputs.py`, `src/storage.py`
  - `tests/test_download.py`, `tests/test_phase2c_images.py` (new)
  - `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`
  - External outputs (outside Git): `D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_val.tar-5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5.torrent` (`64,933` B), `D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent` (`1,410,941` B), `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_val.tar.torrent.part` (`2,097,152` B), `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_val.tar.torrent_state.json`, `D:/OSR-Datasets/downloads/download_manifest.json`.
- **Commands executed**:
  - Bounded `image-net.org` DNS (`socket.getaddrinfo("image-net.org", 443)`) + strict-TLS HTTPS `HEAD` probe (12s timeout, no retries)
  - Strict-TLS `.torrent` download + `download_torrent.py` `parse_torrent`, `validate_torrent_against_plan`, `extract_webseed_urls`, `probe_trackers`, and live `Range: bytes=0-0` probe
  - `scripts/download_torrent.py start` -> `stop` -> `status` -> `recheck` on `ILSVRC2012_img_val.tar`
  - Live `writer.lock` concurrency test (`download_imagenet.lock` vs `download_torrent.py start`)
  - `Get-PSDrive D`, `Get-Item "..\test research\data\ILSVRC2012_img_val.tar"`, `Get-CimInstance Win32_Process -Filter "name like '%python%'"`
  - `& "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v` and `git diff --check`
- **Actual measured results**:
  - **Official `image-net.org` probe**: DNS resolved to `64:ff9b::ab40:4410:443` and `171.64.68.16:443`; HTTPS `HEAD` timed out on both `ILSVRC2012_img_val.tar` and `ILSVRC2012_img_train.tar` (`URLError(TimeoutError('timed out'))`, `24.031s` each).
  - **`ILSVRC2012_img_val.tar` `.torrent` (`5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5`)**: `64,933` B; single-file layout (`6,744,924,160` B, `3,217` pieces @ `2,097,152` B); `url-list` contained 2 plaintext `http://www.image-net.org/...` entries and `https://s3.amazonaws.com/yaroslavvb/ILSVRC2012_img_val.tar` (`0` approved HTTPS web-seeds, `3` rejected, `archive.org` absent); trackers reachable (`https://academictorrents.com/announce.php` reachable; `udp://tracker.opentrackr.org:1337/announce` `11` complete / `17` incomplete at probe, `11`/`19` at recovery).
  - **`ILSVRC2012_img_train.tar` `.torrent` (`a306397ccf9c2ead27155983c254227c0fd938e2`)**: `1,410,941` B; single-file layout (`147,897,477,120` B, `70,524` pieces @ `2,097,152` B); `1` approved HTTPS web-seed (`https://archive.org/download/ILSVRC2012_img_train.tar/ILSVRC2012_img_train.tar`, `0` rejected); trackers reachable (`https://academictorrents.com/announce.php`; `udp://tracker.opentrackr.org:1337/announce` `8` complete / `16` incomplete); live `Range: bytes=0-0` returned HTTP `206` (`final_host: dn720002.ca.archive.org`, `Content-Range: bytes 0-0/147897477120`, `Content-Length: 1`, `15.0s`).
  - **R3 live bounded recovery (`ILSVRC2012_img_val.tar`, `torrent_peer_wire`)**: `start` -> `stop` exited `0` (`32.91s`), `status` reported `verified_pieces: 1` / `3217`, `current_bytes: 2,097,152` B, `status: "paused"`; `recheck` exited `0` confirming `verified_pieces: 1`, `current_bytes: 2,097,152` B preserved on disk (`ILSVRC2012_img_val.tar.torrent.part` = `2,097,152` B).
  - **Live duplicate-writer lock verification**: Concurrent `download_torrent.py start` while `writer.lock` held exited `1` with `"Another writer holds this directory"`; `download_manifest.json` SHA-256 and `partial/` entries remained byte-identical.
  - **Disk & baseline integrity**: `D:` free space = `986,517,688,320` B (`986.52 GB` / `918.77 GiB`); `..\test research\data\ILSVRC2012_img_val.tar` untouched (`6,744,924,160` B, UTC `2026-12-04T04:45:07`); zero active Python processes.
- **Software verification status**: Passed (`50/50` unit and integration tests passing via `unittest discover -s tests -v`; `git diff --check` clean).
- **Known errors and limitations**: Official `image-net.org` endpoints remain unreachable (HTTPS `HEAD` timeout `24.031s`). The `ILSVRC2012_img_val.tar` Academic Torrents descriptor has no `archive.org` web-seed (only plaintext `http://www.image-net.org/...` and unapproved `s3.amazonaws.com`, which is `403`/rejected), so validation transfer uses the verified download-only BEP-3 peer-wire fallback (`allow_peer_wire: true`, `acquisition_method: torrent_peer_wire`); `ILSVRC2012_img_train.tar` uses strict-TLS BEP-19 `archive.org` HTTPS web-seed (`allow_peer_wire: false`). Existing `..\test research\data\ILSVRC2012_img_val.tar` remains damaged and untouched.
- **Pending implementation tasks**:
  1. **R4 (`ILSVRC2012_img_val.tar` full acquisition & verification)**: Resume `ILSVRC2012_img_val.tar` from R3's verified `2,097,152` B (`1/3217` pieces), run pre-promotion `verify_validation_archive` (`6,744,924,160` B, MD5 `29b22e2961454d5413ddabcf34fc5622`, SHA-256 provenance, `50,000` unique IDs & RGB JPEG decode), run `download_torrent.py verify` + `download_imagenet.py verify`, and push Checkpoint 2.
  2. **R5 (`ILSVRC2012_img_train.tar` standalone launch)**: Launch `ILSVRC2012_img_train.tar` (`147,897,477,120` B) via standalone PowerShell process (or lock-protected `init` fallback), push Checkpoint 3, and stop Phase 2C cleanly.
  3. **Post-Phase 2C (Phase 2D / 3)**: Complete & verify `ILSVRC2012_img_train.tar`, run `scripts/inventory_inputs.py --finalize`, smoke + regression, and production dataset construction.
- **Research decisions requiring approval**: None (all required ILSVRC2012 CLS-LOC inputs authorized on 2026-12-08; scientific methodology v1.2 unchanged).
- **Paths to supporting files**: `configs/images.plan.json`, `scripts/download_imagenet.py`, `scripts/download_torrent.py`, `scripts/inventory_inputs.py`, `src/storage.py`, `tests/test_download.py`, `tests/test_phase2c_images.py`, `docs/DOWNLOADS.md`, `D:/OSR-Datasets/downloads/download_manifest.json`.
- **Relevant Git commit identifiers**: Base `origin/main` at `fe0d36e` (Phase 2C Checkpoint 1 commit created immediately following this status update).

## Phase 1 Checkpoint 3 — Complete Annotation Inventory, Storage Capacity Reconciliation, & Clean Phase 1 Stop

- **Last updated date**: 2026-12-08
- **Current research phase**: Phase 1 — ILSVRC2012 CLS-LOC acquisition, annotation inventory, and storage reconciliation (Checkpoint 3 / Phase 1 complete; stopped cleanly ahead of large JPEG transfers).
- **Approved tasks**: Create external Phase 1 config `D:/osr_phase1.yaml`; run complete offline annotation inventory via `scripts/inventory_inputs.py` (safe devkit extraction, 1,000-WNID / 50,000-validation reconciliation, train & validation XML inventory, 1,000-class CSV); run storage capacity reconciliation via `src/build.py --estimate-storage`; export sanitized aggregate artifacts to `docs/storage/`; update status/docs; verify full test suite and Phase 1 stop boundary; commit and push Checkpoint 3.
- **Completed implementation**:
  - Created external config `D:/osr_phase1.yaml` outside Git preserving all `configs/production.yaml` methodology/schema defaults with Phase 1 paths (`destination: D:/OSR-Datasets`, `devkit: D:/OSR-Datasets/devkit/data`, `devkit_archive`, `train_xml`, `validation_xml`, `validation_archive_requires_replacement: true`, `download_root`).
  - Executed `scripts/inventory_inputs.py --config D:/osr_phase1.yaml --aggregate-out D:/OSR-Datasets/inventory/aggregate`: safely extracted `meta.mat` and `ILSVRC2012_validation_ground_truth.txt` into `D:/OSR-Datasets/devkit/data`, verified `1,000` official WNIDs (`1..1000`) and `50,000` ordered validation labels (`ILSVRC2012_val_00000001`..`ILSVRC2012_val_00050000`), inventoried all `544,546` training XMLs and `50,000` validation XMLs, and generated `train.json`, `validation.json`, `candidates.json`, `class_distribution.csv`, and aggregate outputs outside Git.
  - Executed `src/build.py --config D:/osr_phase1.yaml --estimate-storage --inventory D:/OSR-Datasets/inventory/candidates.json --estimate-out D:/OSR-Datasets/inventory/STORAGE_ESTIMATE.json` and reconciled itemized retained storage and peak simultaneous disk usage against `D:` free space (`986.52 GB` / `918.77 GiB`).
  - Confirmed `D:/OSR-Datasets/smoke-v1.2/ImageNet-Instance-Foreground/reports/STORAGE_ESTIMATE.json` remained completely untouched (`11,087` bytes, SHA-256 `37A71898D1996B4D89EFE23D5C6859974C4C331653A6746E7F7F4688F9679ED2`).
  - Exported path-sanitized aggregate files (`docs/storage/STORAGE_ESTIMATE.json`, `docs/storage/candidates_summary.json`, `docs/storage/class_distribution.csv`) without sample-level IDs, user-home paths, or credentials, and updated `docs/storage/README.md`, `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, and `docs/CHANGELOG.md`.
  - Verified Phase 1 stop boundary: `../test research/data/ILSVRC2012_img_val.tar` (`6,744,924,160` bytes, mtime `2026-12-04T04:45:07Z`) untouched, `ILSVRC2012_img_train.tar` not downloaded/started, and no `ImageNet-BBox`/`ImageNet-Instance-Foreground` construction or training started.
- **Files created or modified**:
  - `docs/storage/STORAGE_ESTIMATE.json` (new, path-sanitized aggregate)
  - `docs/storage/candidates_summary.json` (new, aggregate-only, no sample-level IDs)
  - `docs/storage/class_distribution.csv` (new, 1,000-class aggregate counts)
  - `docs/storage/README.md`, `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`
  - External outputs (outside Git): `D:/osr_phase1.yaml`, `D:/OSR-Datasets/devkit/data/{meta.mat,ILSVRC2012_validation_ground_truth.txt}`, `D:/OSR-Datasets/inventory/{train.json,validation.json,candidates.json,class_distribution.csv,STORAGE_ESTIMATE.json,aggregate/candidates_summary.json,aggregate/class_distribution.csv}`
- **Commands executed**:
  - `& "..\test research\.venv\Scripts\python.exe" scripts/inventory_inputs.py --config D:/osr_phase1.yaml --aggregate-out D:/OSR-Datasets/inventory/aggregate`
  - `& "..\test research\.venv\Scripts\python.exe" src/build.py --config D:/osr_phase1.yaml --estimate-storage --inventory D:/OSR-Datasets/inventory/candidates.json --estimate-out D:/OSR-Datasets/inventory/STORAGE_ESTIMATE.json`
  - `Get-PSDrive D`, `Get-Item` / `Get-FileHash` on `smoke-v1.2` `STORAGE_ESTIMATE.json` and `ILSVRC2012_img_val.tar`
  - `& "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v` and `git diff --check`
- **Actual measured results**:
  - **Official metadata**: `1,000` WNIDs (`1..1000`, all `n\d{8}`, `1,000/1,000` represented in both train and validation); `50,000` validation ground-truth labels (`ILSVRC2012_val_00000001`..`ILSVRC2012_val_00050000`). SHA-256: `meta.mat` `e159ee2fe4bcc4d03e7429e7ff35e6ec553b2a901018b559f400a2b0ae117a30`, `ILSVRC2012_validation_ground_truth.txt` `88d44095bd81cb785618db8e72eeb025fa1f646adf359d9b0efbf625244e0df3`.
  - **Train XML (`ILSVRC2012_bbox_train_v2.tar.gz`)**: `544,546` total XMLs -> `523,966` candidate eligible images, `20,580` excluded (`19,956` `NO_VALID_TARGET`, `624` `XML_ID_MISMATCH`), `593,173` valid candidate boxes (`1.13208`/image), `21,439` rejected objects (`21,439` mismatched labels, `0` invalid boxes).
  - **Validation XML (`ILSVRC2012_bbox_val_v3.tgz`)**: `50,000` total XMLs -> `50,000` candidate eligible images, `0` excluded, `80,477` valid candidate boxes (`1.60954`/image), `0` rejected objects.
  - **Combined candidate baseline**: `573,966` candidate eligible sources, `673,650` valid candidate boxes (`1.17368` boxes/source).
  - **Storage capacity reconciliation (`D:` free space = `986,521,346,048` B / `986.52 GB` / `918.77 GiB`)**:
    - Final steady-state permanent storage (`ImageNet-BBox` + `ImageNet-Instance-Foreground` + compacted SQLite + NTFS overhead): `135,968,354,513` B (`135.97 GB` / `126.63 GiB`, `91.89%` saved vs v1.1 `1.68 TB`).
    - Peak simultaneous disk usage (`low_localized.streaming_classwise`, including `154,642,401,280` B required downloads for `ILSVRC2012_img_train.tar` + replacement `ILSVRC2012_img_val.tar`, `2,100,000,000` B streaming temp, `12,358,315,241` B SQLite transient, `20,395,253,177` B 15% safety): `325,464,324,211` B (`325.46 GB` / `303.11 GiB`), leaving `661.06 GB` (`615.66 GiB`) free margin on `D:`. Full extraction peak: `478.46 GB`; all-image stress streaming peak: `610.90 GB` (all fit on `D:`).
- **Software verification status**: Passed (`33/33` unit and acceptance tests passed in `88.917s` via `unittest discover -s tests -v`; `git diff --check` clean).
- **Known errors and limitations**: Official `image-net.org` endpoints timed out on HTTPS `HEAD` during Phase 1; training XML was acquired via strict-TLS BEP-19 `archive.org` web-seed fallback. Candidate eligibility reflects XML syntax, WNID membership, and raw box ordering only; final eligibility requires JPEG decoding, EXIF frame validation, and coordinate projection in Phase 2. Existing `../test research/data/ILSVRC2012_img_val.tar` remains damaged and untouched.
- **Pending implementation tasks (Phase 2 continuation steps)**:
  1. Acquire verified `ILSVRC2012_img_train.tar` (`147,897,477,120` bytes, MD5 `1d675b47d978889d74fa0da5fadfb00e`) and verified replacement `ILSVRC2012_img_val.tar` (`6,744,924,160` bytes, MD5 `29b22e2961454d5413ddabcf34fc5622`) via `scripts/download_imagenet.py` / `scripts/download_torrent.py` under `D:/OSR-Datasets/downloads/`.
  2. Run `scripts/inventory_inputs.py --config D:/osr_phase1.yaml --finalize` after setting `train_archive`, `validation_archive`, `train_expected_xml: 544546`, and `validation_expected_xml: 50000` to generate `D:/OSR-Datasets/inventory/verified.json`.
  3. Set `verified_inventory: D:/OSR-Datasets/inventory/verified.json`, run `src/build.py --smoke` + `scripts/regression.py` against the current config/code, and then launch full `src/build.py --config D:/osr_phase1.yaml` production construction and final audit.
- **Research decisions requiring approval**: None (all required ILSVRC2012 CLS-LOC inputs authorized by researcher on 2026-12-08; scientific methodology v1.2 unchanged).
- **Paths to supporting files**: `docs/storage/STORAGE_ESTIMATE.json`, `docs/storage/candidates_summary.json`, `docs/storage/class_distribution.csv`, `docs/storage/README.md`, `docs/DOWNLOADS.md`, `D:/osr_phase1.yaml`, `D:/OSR-Datasets/inventory/{candidates.json,class_distribution.csv,STORAGE_ESTIMATE.json}`, `D:/OSR-Datasets/devkit/data/{meta.mat,ILSVRC2012_validation_ground_truth.txt}`.
- **Relevant Git commit identifiers**: Checkpoint 2 at `cd4011f` (Checkpoint 3 commit created immediately following verification).

## Phase 1 Checkpoint 2 — Bounded connectivity check & `ILSVRC2012_bbox_train_v2.tar.gz` acquisition

- **Last updated date**: 2026-12-08
- **Current research phase**: Phase 1 — ILSVRC2012 CLS-LOC acquisition, annotation inventory, and storage reconciliation (Checkpoint 2 complete; full annotation inventory & storage capacity reconciliation next).
- **Approved tasks**: Bounded HTTPS connectivity check to `image-net.org`; acquisition and live piece-recovery verification of `ILSVRC2012_bbox_train_v2.tar.gz` (`20,861,852` bytes, MD5 `9271167e2176350e65cfe4e546f14b17`); verification of both Phase 1 archives via `download_imagenet.py`; Checkpoint 2 sync ahead of Milestone E inventory.
- **Completed implementation**:
  - Executed bounded HTTPS probe to `https://image-net.org/data/ILSVRC/2012/ILSVRC2012_bbox_train_v2.tar.gz`: DNS resolved (`171.64.68.16`, `64:ff9b::ab40:4410`, 11.11s), `HEAD` timed out (`URLError`, 24.03s).
  - Verified relocated Academic Torrents descriptor (`13,329` bytes, `info_hash` `28202f4f8dde5c9b26d406f5522f8763713e605b`, `637` pieces at `32,768` bytes, `986.55 GB` free on `D:`), read-only tracker availability (`academictorrents.com` HTTPS reachable; `tracker.opentrackr.org` UDP reachable, 2 seeders), and strict-TLS BEP-19 HTTPS `archive.org` Range `206` probe (`bytes 0-0/20861852`, plaintext `http://www.image-net.org/...` web-seed rejected).
  - Exercised live recovery on `ILSVRC2012_bbox_train_v2.tar.gz` via `scripts/download_torrent.py`: `start` -> cooperative `stop` mid-transfer (`5/637` pieces, `163,840` bytes paused cleanly with exit 0) -> `status` -> `recheck` (`5/637` pieces verified) -> `start` resume to completion (`637/637` pieces verified), atomic promotion to `D:/OSR-Datasets/downloads/completed/ILSVRC2012_bbox_train_v2.tar.gz`, and registration in `D:/OSR-Datasets/downloads/download_manifest.json` (`acquisition_method: torrent_webseed`).
  - Confirmed `download_imagenet.py verify`, `download_imagenet.py status`, `download_torrent.py verify`, and `download_imagenet.py run --plan configs/annotations.plan.json --approved` all succeed reusing both verified archives with zero redownloads.
  - Confirmed neither `ILSVRC2012_img_val.tar` nor `ILSVRC2012_img_train.tar` was started, and `../test research/data/ILSVRC2012_img_val.tar` remains untouched.
- **Files created or modified**:
  - `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`
  - External outputs (outside Git): `D:/OSR-Datasets/downloads/completed/ILSVRC2012_bbox_train_v2.tar.gz`, `D:/OSR-Datasets/downloads/partial/ILSVRC2012_bbox_train_v2.tar.gz.torrent_state.json`, `D:/OSR-Datasets/downloads/download_manifest.json`
- **Commands executed**:
  - Bounded `image-net.org` DNS + HTTPS `HEAD` probe (12s timeout) and `Get-PSDrive D`
  - `scripts/download_torrent.py start` + `stop` + `status` + `recheck` + `start` (resume) + `verify`
  - `scripts/download_imagenet.py verify`, `status`, and `run --plan configs/annotations.plan.json --approved`
  - `tarfile` member safety check and MD5 / SHA-256 verification on `ILSVRC2012_bbox_train_v2.tar.gz`
  - `& "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v` and `git diff --check`
- **Actual measured results**:
  - `ILSVRC2012_bbox_train_v2.tar.gz`: `20,861,852` bytes, MD5 `9271167e2176350e65cfe4e546f14b17` (matches reference), SHA-256 `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7`, `637/637` torrent pieces verified, `545,546` tar members (`544,546` regular XML files, `1,000` WNID directories, `0` unsafe members).
  - `ILSVRC2012_devkit_t12.tar.gz`: `2,568,145` bytes, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953` (reused without redownload).
  - Full test suite: `Ran 33 tests — OK`.
- **Software verification status**: Passed (`33/33` unit and acceptance tests passing; `git diff --check` clean).
- **Known errors and limitations**: Official `image-net.org` endpoint timed out on HTTPS `HEAD`; training XML acquired via strict-TLS BEP-19 `archive.org` web-seed with Academic Torrents piece verification and trusted reference MD5 validation. Existing `../test research/data/ILSVRC2012_img_val.tar` remains damaged and untouched.
- **Pending implementation tasks**:
  1. Milestone E (Checkpoint 3): Extract devkit safely outside Git, run complete training + validation annotation inventory via `scripts/inventory_inputs.py`, reconcile `STORAGE_ESTIMATE.json` against `D:` free space (`986.55 GB` / `918.80 GiB`), export path-sanitized aggregate inventory/storage docs to `docs/storage/`, and stop cleanly ahead of large JPEG acquisition.
- **Research decisions requiring approval**: None (all required ILSVRC2012 CLS-LOC inputs authorized by researcher on 2026-12-08).
- **Paths to supporting files**: `configs/annotations.plan.json`, `scripts/download_imagenet.py`, `scripts/download_torrent.py`, `docs/DOWNLOADS.md`, `D:/OSR-Datasets/downloads/download_manifest.json`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_devkit_t12.tar.gz`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_bbox_train_v2.tar.gz`, `D:/OSR-Datasets/downloads/partial/ILSVRC2012_bbox_train_v2.tar.gz.torrent_state.json`.
- **Relevant Git commit identifiers**: Checkpoint 1 at `3a2897b` (Checkpoint 2 commit created immediately following this status update).

## Phase 1 Checkpoint 1 — Acquisition tooling, torrent relocation, and devkit verification

- **Last updated date**: 2026-12-08
- **Current research phase**: Phase 1 — ILSVRC2012 CLS-LOC acquisition, annotation inventory, and storage reconciliation (Checkpoint 1 complete; `ILSVRC2012_bbox_train_v2.tar.gz` acquisition next).
- **Approved tasks**: Implement Phase 1 acquisition/registration/torrent tooling and inventory/capacity reconciliation code; relocate `.torrent` descriptor outside Git; verify and register locally placed `ILSVRC2012_devkit_t12.tar.gz`; checkpoint progress to GitHub before bounded connectivity check and `ILSVRC2012_bbox_train_v2.tar.gz` acquisition.
- **Completed implementation**:
  - Updated `.gitignore` with `*.tgz` and `*.torrent` defense-in-depth rules.
  - Added `register` action (`--plan`, `--file`, `--move` without requiring `--approved`) and local-complete `HEAD`-skipping reuse to `scripts/download_imagenet.py`.
  - Added stdlib-only `scripts/download_torrent.py` (`start`, `status`, `stop`, `recheck`, `verify`) with strict bencode parsing, raw-slice `info_hash` check, read-only tracker probe (`numwant=0`, zero upload/seeding), strict-TLS BEP-19 HTTPS `url-list` allowlist (`archive.org` / `*.archive.org`, `image-net.org` / `www.image-net.org`), per-32 KiB piece SHA-1 checkpointing, full MD5 + archive validation, and plan-compatible `download_manifest.json` registration.
  - Updated `src/storage.py`, `scripts/inventory_inputs.py`, `src/capacity.py`, `src/build.py`, and `src/reports.py` for safe devkit extraction, 1,000-WNID / 50,000-validation reconciliation, class distribution output, and inventory-backed storage capacity estimation.
  - Relocated `ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent` (`13,329` bytes) from repository root to `D:/OSR-Datasets/downloads/torrents/`.
  - Verified and registered `ILSVRC2012_devkit_t12.tar.gz` into `D:/OSR-Datasets/downloads/completed/ILSVRC2012_devkit_t12.tar.gz` and `D:/OSR-Datasets/downloads/download_manifest.json` (`acquisition_method: local_register`); repo root contains zero archives or `.torrent` files.
- **Files created or modified**:
  - `.gitignore`
  - `scripts/download_imagenet.py`
  - `scripts/download_torrent.py` (new)
  - `scripts/inventory_inputs.py`
  - `src/storage.py`
  - `src/capacity.py`
  - `src/build.py`
  - `src/reports.py`
  - `tests/test_download.py`
  - `tests/test_pipeline.py`
  - `tests/test_phase1_acceptance.py` (new)
  - `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`
- **Commands executed**:
  - `git status -sb` and `git fetch origin`
  - `scripts/download_imagenet.py register --plan configs/annotations.plan.json --file ILSVRC2012_devkit_t12.tar.gz --move`
  - `scripts/download_imagenet.py status` and `scripts/download_imagenet.py verify`
  - Tar safety check (`tarfile.open(..., "r:gz")`) and SHA-256 / MD5 digest check on registered devkit
  - `& "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v`
  - `git diff --check`
- **Actual measured results**:
  - `ILSVRC2012_devkit_t12.tar.gz`: `2,568,145` bytes, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`; tar inspection: `18` members (`15` regular files, `3` directories, `0` unsafe members).
  - Relocated `.torrent` descriptor: `13,329` bytes at `D:/OSR-Datasets/downloads/torrents/ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent`.
  - Existing `../test research/data/ILSVRC2012_bbox_val_v3.tgz` (`2,221,290` bytes) and `../test research/data/ILSVRC2012_img_val.tar` (`6,744,924,160` bytes, damaged) verified untouched.
  - Full test suite: `Ran 33 tests in 79.652s — OK` (`test_archives`: 2, `test_download`: 10, `test_phase1_acceptance`: 3, `test_pipeline`: 18).
- **Software verification status**: Passed (`33/33` unit and acceptance tests passing; `git diff --check` clean).
- **Known errors and limitations**: `ILSVRC2012_bbox_train_v2.tar.gz` has not yet been acquired; live connectivity to `image-net.org` and Academic Torrents web-seed remains to be checked in Milestone D. Existing `../test research/data/ILSVRC2012_img_val.tar` remains damaged and untouched.
- **Pending implementation tasks**:
  1. Milestone D (Checkpoint 2): Bounded connectivity check to `image-net.org`, acquisition of `ILSVRC2012_bbox_train_v2.tar.gz` (`20,861,852` bytes, MD5 `9271167e2176350e65cfe4e546f14b17`) via HTTPS or `scripts/download_torrent.py` (exercising `stop`, `recheck`, `start`, and `verify`), and manifest registration.
  2. Milestone E (Checkpoint 3): Full annotation inventory (`scripts/inventory_inputs.py`), `STORAGE_ESTIMATE.json` reconciliation, and sanitized aggregate export to `docs/storage/`, stopping cleanly ahead of large JPEG transfers.
- **Research decisions requiring approval**: None (all required ILSVRC2012 CLS-LOC inputs authorized by researcher on 2026-12-08).
- **Paths to supporting files**: `configs/annotations.plan.json`, `scripts/download_imagenet.py`, `scripts/download_torrent.py`, `scripts/inventory_inputs.py`, `docs/DOWNLOADS.md`, `D:/OSR-Datasets/downloads/download_manifest.json`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_devkit_t12.tar.gz`, `D:/OSR-Datasets/downloads/torrents/ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent`.
- **Relevant Git commit identifiers**: Prior `origin/main` at `ee3ef89` (Checkpoint 1 commit created immediately following this status update).

## Acquisition blocked before the first byte

At preparation checkpoint 837d62f and on exit, the verified state is zero downloaded bytes. Automatic approval review blocked detached Start-Process. The [PowerShell run block](DOWNLOADS.md) ran in a session with Python launcher 29272 and worker 14764. The manager exhausted its initial training XML HEAD attempt and four default retries, exiting 1 with URLError. Confirmed both processes absent, status {}, no manifest yet and no partial or completed files. See D:/OSR-Datasets/downloads/logs/20261208-105340.err and .out. No writer remains active.

Separate urllib HEAD checks timed out for the release page and devkit on the official host, including a devkit check on www. DNS resolved and the training connection was observed in SYN_SENT. Hugging Face ILSVRC/imagenet-1k metadata listed 339 entries with no matching archives. A Kaggle listing API probe returned 404. No access restrictions changed. Files changed for this handoff are PROJECT_STATUS.md and CHANGELOG.md. Checks included Get-Process, Get-NetTCPConnection, Test-Path, Get-ChildItem, manager status and git diff --check.

Restore HTTPS access to image-net.org or supply authorized copies of both plan files under D:/OSR-Datasets/downloads/completed. For a network retry repeat the logged block. For local copies verify both reference MD5s and archive structure before offline inventory, since an unrecorded file can still trigger manager HEAD. Verify both entries individually before relying on manager verify. Reconcile labels and counts, update capacity and prove live recovery before large transfers. Original damaged JPEG tar untouched. No image acquisition, production smoke, construction or final audit has run.

## Acquisition authorization and checkpoint policy

Fetched origin and checked git status -sb and git log -5. Clean main matched 4c94b56. Updated AGENTS.md, README.md, this status, DOWNLOADS.md, CHANGELOG.md and the acquisition paragraph and history in IMPLEMENTATION_RECORD.md. Reviewed with git diff --check. Scientific v1.2 settings and prior verification stand. Both official hostnames timed out on 18-second curl HEAD probes. Get-PSDrive reported 918.80 GiB free on D. Manager status was empty. Follow [download instructions](DOWNLOADS.md) for independent recovery and controls. Resolve checkpoint IDs with git log --oneline -- docs/PROJECT_STATUS.md.

## Transfer preparation after 4068fab

Verified the policy push with git ls-remote origin refs/heads/main. Reviewed scripts/download_imagenet.py and scripts/inventory_inputs.py. Python 3.12.10 plan assertions passed for two distinct official-host entries, 16-byte MD5 values and a combined 29,000,000-byte cap. Get-FileHash -Algorithm MD5 reconfirmed f4cd18b5ea29fe6bbea62ec9c20d80f0 on the existing validation XML. Reuse prior loopback evidence below. No provider range proof yet. Updated this status and [exact PowerShell commands](DOWNLOADS.md). Run git diff --check before commit.

## Prior implementation and evidence at 4c94b56

Approved scope covers storage optimization, correctness, capacity measurement and acquisition preparation. Inspected main, origin, history and the aa4f207 handover after fetch. Commit afa16b7 updates src, configs/production.yaml, configs/METADATA_SCHEMA.json and pipeline tests. This follow-up adds scripts/{regression,measure_storage,inventory_inputs,download_imagenet}.py, tests/test_download.py, configs/annotations.plan.json, docs/storage, docs/DOWNLOADS.md and updates README, record, dataset card, status and changelog. Resolve its commit with git log -1 --diff-filter=A -- scripts/download_imagenet.py.

Using the existing sibling test research Python environment, pinned upstream and both verified checkpoints, ran these commands from the checkout.

| Command | Observed result |
| --- | --- |
| python -m unittest discover -s tests -v | 22 passed in 34.886 s. Loopback includes a new process resuming at byte 4,194,304, byte equality, completed-file reuse, pause, retries, changed validators, ignored or invalid ranges, denial, 416 and corruption. |
| python -u src/build.py --smoke twice | D:/OSR-Datasets/smoke-v1.2, 5 sources, 7 prompts, 3 passed QC, 4 flagged in 40.34 s. Restart reused 7 with zero new in 7.94 s. |
| python scripts/regression.py | [All seven matched](storage/regression.json), 51 shared fields and one diagnostic replay checked. 49.01% smaller. Historical smoke-v1.1 preserved. |
| python scripts/measure_storage.py | [128 sources and 206 instances](storage/sample.json), 34,693,891 logical bytes, 55,128,246 observed peak. |
| python src/build.py --estimate-storage | [Storage assumptions](storage/README.md). About 161.28 GB steady and 359.61 GB incremental peak with replacement validation archive. |
| python scripts/inventory_inputs.py --help | CLI checked. Real inventory requires official devkit and training XML. |
| Get-FileHash, Python tarfile and Pillow checks, Get-PSDrive, metadata-only HEAD and Kaggle inspection | [Archive audit](storage/archive_check.json) and [acquisition notes](DOWNLOADS.md). |

## Blockers and next authorized work

Local validation XML archive is complete by count and matches its reference digest. The 80,477 provisional boxes require official label reconciliation. Eight validation JPEG members failed identification and RGB decoding. The archive checksum differs from reference. Preserve originals and obtain a verified replacement or verified repair before production. No training archive, training XML or devkit found. Official server timed out and byte recovery on a live provider remains unverified.

Acquire the two [phase one archives](DOWNLOADS.md), inventory candidates, re-estimate storage and proceed directly to verified image acquisition when checks pass. Finalize checksums and counts, run smoke and regression with the production configuration, build both datasets, inspect duplicate conflicts and audit outputs. No method decisions pending. No training, new benchmarks or OSR evaluation.

## Historical v1.1 snapshot, superseded by the checks above

Updated 2026-12-07 · Methodology 1.1 · Production construction blocked

## Approved scope and implementation

Build ImageNet-BBox and ImageNet-Instance-Foreground for official train and validation. Commit 9e7cdbd adds src/{build,storage,vision,instance,reports}.py, tests/test_pipeline.py, configs/production.yaml, requirements.txt, README.md, docs/IMPLEMENTATION_RECORD.md and docs/DATASET_CARD.md. This update adds docs/smoke aggregate reports and updates project status and change log. Base setup was 40e35d3.

## Evidence

PowerShell Get-FileHash verified both checkpoints. The existing test research Python 3.12.10 environment ran the following commands with Git on PATH.

- python -m unittest discover -s tests -v passed 7/7.
- python src/build.py --smoke extracted 7/7 instances on five validation sources in 27.61 seconds. A restart reused all seven in 2.67 seconds. Three passed QC and four were flagged. All 57 PNG hashes including the contact sheet matched the earlier development run.
- python src/build.py stopped on insufficient projected space before production ingestion.

See [smoke results](smoke/DATASET_GENERATION_REPORT.md), [audit](smoke/DATASET_INTEGRITY_REPORT.md) and [environment](smoke/REPRODUCIBILITY_MANIFEST.json). Local outputs are under D:\OSR-Datasets\smoke-v1.1, including ImageNet-Instance-Foreground\reports\contact.png. Earlier development smoke data remains separate under D:\OSR-Datasets\smoke.

## Blockers and remaining work

The sibling research directory contains ILSVRC2012_img_val.tar, 36,149 validation XML files and a partial extracted JPEG cache. Training photos, train XMLs and official devkit were not found. Official host requests timed out. Hugging Face returned 403. Kaggle browsing now works. Competition access remains gated. Supply authorized complete inputs, extract the full validation archive and provision sufficient storage. Estimated output with allowance is 1.68 TB versus 986.56 GB free on D:. Rerun smoke after configuring a fresh destination, then construct both datasets, inspect duplicate candidates, audit full manifests and publish aggregate results.

No new research decision is required for smoke verification. The implementation uses exact matching raw boxes, corrected boxes, WNID and nonempty final masks for automatic duplicate confirmation. Other candidates require review. Full-scale throughput, source integrity and devkit ingestion remain unverified. Python warning capture may miss native decoder stderr. Source index construction requires memory for all paths. No training or OSR evaluation ran.

## Readiness check · 2026-12-07

The former download hold ended on 2026-12-08. At 6fa8be1 the signed-in Kaggle Data page listed 2,025,721 files totaling 167.62 GB. It still required joining and accepting rules. No competition enrollment, terms acceptance, transfer or production run occurred. Kaggle lists mapping and solution files. The current loader requires devkit meta.mat and ILSVRC2012_validation_ground_truth.txt, whose inclusion could not be verified.

Rechecked with git status, git ls-remote, Get-PSDrive, nvidia-smi, python -m unittest discover -s tests -v and read-only Python tarfile, SQLite and Parquet checks. The validation tar contained 50,000 distinct JPEG stems. All 36,149 local XML stems matched, leaving 13,851 without local XML. This was an inventory check, not a full decode. The configured train images, train XMLs, extracted validation directory and devkit are absent. CUDA and both weight hashes passed. All seven tests passed. Smoke code and config hashes matched. All seven saved instances passed artifact and pixel checks. Master and final tables contained seven unique IDs each, with 60 and 22 columns respectively. Only docs/PROJECT_STATUS.md changed. No methodology change.

## Historical setup

Updated 2026-12-07 · Repository setup · Methodology v1.0

## Approved and completed work

Inspected the initial README and Git configuration. Migrated the approved preprocessing specification, established repository rules and initialized project tracking. The active method is C2 with adaptive dilation.

Updated [README](../README.md). Added [AGENTS.md](../AGENTS.md), [.gitignore](../.gitignore), [implementation record](IMPLEMENTATION_RECORD.md), [change log](CHANGELOG.md), this status file and .gitkeep in configs, src, scripts, tests and results.

## Verification

PowerShell Get-ChildItem and Get-Content inspected the checkout. Get-FileHash measured the original Downloads/OSR_Research_Implementation_Record.docx SHA-256 as
`522d85901f7ad2a329c22566643c8f98b84193ea6b4005748ae9710c40e8a64c`.

PowerShell ZipFile.OpenRead and XML traversal extracted word/document.xml. Ordered text matched after removing Markdown formatting and normalizing whitespace. All 8 tables matched row widths across 88 rows and 239 cells, including 60 schema fields. Archive metrics are historical. No executable pipeline, dataset checks, training or benchmarks ran during setup.

## Git provenance

Base commit `ceb7cb50099ec9084353481c48ddf0cd28f510bd`. Git was outside PATH, so use the local Programs/Git/cmd/git.exe. Setup workflow uses git status, git add, git diff --cached --check, git commit and git push origin main. Resolve the setup commit with `git log -1 --diff-filter=A --format=%H -- docs/IMPLEMENTATION_RECORD.md`.

### 2026-12-09 Phase A — Reconcile clean recovery and empty training transfer (parent 793902a)
Preparation only. No acquisition, production or training. See PRE_DATASET_READINESS.md for evidence and outstanding gates.

### 2026-12-09 Phase A — Point production at canonical archives and pin replacement SHA256 (parent 6e9317d)
Preparation only. No acquisition, production or training. See PRE_DATASET_READINESS.md for evidence and outstanding gates.

### 2026-12-09 Phase A — Add bounded letterboxing and native crop recovery (parent 83c80b6)
Preparation only. No acquisition, production or training. See PRE_DATASET_READINESS.md for evidence and outstanding gates.

### 2026-12-09 Phase A — Match natural crops to native masks and preserve exposure identities (parent c40b4f4)
Preparation only. No acquisition, production or training. See PRE_DATASET_READINESS.md for evidence and outstanding gates.

### 2026-12-09 Phase A — Verify production gates and replay seven stored foreground instances (parent a9bb0f8)
Preparation only. No acquisition, production or training. See PRE_DATASET_READINESS.md for evidence and outstanding gates.

Phase A closeout on 2026-12-09 covers recovery, readiness, in-memory ablation preparation and synthetic geometry checks only. Production commits 6e9317d, 83c80b6, c40b4f4, a9bb0f8 and 8e1d853 cover configs/production.yaml, src/build.py, readiness.py, ablation.py, scripts/check_ablation.py and focused tests. Experimental 70cc605 and 985613a cover candidate search, batching and metrics. Ran unittest discovery (54/54 production and 2/2 experimental), check_ablation.py (7/7) and local digest and inventory checks. See [readiness](PRE_DATASET_READINESS.md) for commands, measurements and gates, [audit](RECOVERY_AUDIT.md) for corrected failures and [plan](EXPERIMENT_PLAN.md) for pending geometry, noise, model and partition approvals. Training input 0/70524 pieces. Await researcher standalone transfer and Phase B. Resolve this report commit with git log -1 --diff-filter=A --format=%H -- docs/PRE_DATASET_READINESS.md.

### 2026-12-09 Phase A — Record Phase A evidence, experimental boundaries and blocked handoff (parent 8e1d853)
Preparation only. No acquisition, production or training. See PRE_DATASET_READINESS.md for evidence and outstanding gates.
