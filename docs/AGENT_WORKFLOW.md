# OSR Research — Permanent Agent Operational Workflow

This document consolidates all approved operational policies, safety rules, verification procedures, and synchronization safeguards across `AGENTS.md` and `docs/*`. It governs **how** work is executed in `osr-research` across all phases and sessions.

- Scientific preprocessing specifications, mathematical operations, thresholds, and metadata schemas belong exclusively in [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md) (currently frozen at v1.3, `C0 + D_adapt`).
- Approved training/evaluation experimental conditions, hypotheses, and pending-review parameters belong exclusively in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md).
- Research questions, historical alternatives, experimental evidence, rationale and the record of researcher decisions belong in [`RESEARCH_DECISIONS.md`](RESEARCH_DECISIONS.md).
- Centralized bug, defect, and operational-constraint tracking belongs exclusively in [`BUG_TRACKER.md`](BUG_TRACKER.md).
- Current milestone progress and blockers belong in [`PROJECT_STATUS.md`](PROJECT_STATUS.md), and point-in-time recovery audit evidence belongs in [`RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md).

---

## 1. Repository identity and runtime

Use the existing Windows checkout of [osr-research](https://github.com/aashutoshraj521/osr-research) on `main` for all research, experiments, testing, training, implementation and documentation. Use `.\.venv\Scripts\python.exe` with the pinned requirements. Run commands from the checkout root. Keep model weights and datasets outside Git.

The production foreground extraction policy is **`C0 + D_adapt`** (v1.3, zero DINOv2 during extraction). Experimental results require researcher approval before adoption. Record methodological changes in the versioned implementation record.

Use C: exclusively for execution, datasets, checkpoints, logs, caches, temporary files, training and evaluation. The sole external workspace is C:/OSR-Training/. Use the project .venv and C: paths for TEMP, TMP, model caches, Python imports and subprocesses. Check local settings, environment overrides, redirected paths and scheduled actions before execution. Refuse other volumes and legacy actions. Keep only the main checkout of osr-research active for research and development.

The verified study uses study/dataset.json, v1.3-c0/ and acquisition/ within that workspace. Place training outputs in runs/ and evaluation outputs under the same workspace. Keep signed YAML, manifests, construction evidence and relocation receipts byte-identical. Compare historical source paths lexically. Use the verified C: copies for every filesystem operation.

For a new construction, copy configs/production.yaml outside Git and explicitly set destination to a fresh absolute directory beneath C:/OSR-Training/builds/. Require the same destination for supervisor and builder. Use a dedicated analysis output for each build. Resume only a matching incomplete run. Protect the verified dataset, its receipts and acquisition records. The retired supervisors were unregistered. Require new, independently authorized C: actions for future jobs.

## 2. Mandatory Startup Inspection

Every session and task must begin by executing the **11-step mandatory startup procedure** defined in [`AGENTS.md`](../AGENTS.md) before modifying files, running mutating commands, or continuing prior work:

1. Confirm working directory and `osr-research` repository identity (`git rev-parse --show-toplevel`, `git remote -v`).
2. Inspect local Git state (`git status -uall`, `git branch -vv`, `git log -n 10 --oneline`).
3. Check remote synchronization (`git fetch origin` and compare `HEAD` vs `origin/main`), applying the **GitHub-unavailable fallback** if GitHub cannot be reached (record exact error, preserve local Git inspection against last fetched refs, never fabricate remote sync, and proceed only with safe local verification/commits while reporting the sync blocker).
4. Inspect any uncommitted, untracked, or unpushed local changes before editing.
5. Read `AGENTS.md` and `docs/AGENT_WORKFLOW.md`.
6. Read `docs/IMPLEMENTATION_RECORD.md`, `docs/EXPERIMENT_PLAN.md`, and the relevant entries in `docs/RESEARCH_DECISIONS.md`.
7. Read `docs/BUG_TRACKER.md`, `docs/PROJECT_STATUS.md`, `docs/RECOVERY_AUDIT.md`, and `docs/DOWNLOADS.md`.
8. Inspect relevant `configs/` and `scripts/` / `src/` / `tests/` files for the requested scope.
9. Inspect active processes (`Win32_Process` / Python), lock files (`C:/OSR-Training/acquisition/downloads/writer.lock`), drive capacity (`Get-PSDrive C`), and external download/dataset state without mutating healthy ongoing processes or data.
10. Confirm task scope and authorization strictly from the researcher's prompt and recorded approvals, reporting conflicts before altering methodology.
11. Maintain **continuous adherence throughout the task without relying on previous AI conversation history, account identity, or session memory** — treat repository files, Git history, and verified disk state as the sole ground truth across sessions and interruptions.

## 3. Safe Git Synchronization

- Always inspect `git status -uall`, `git branch -vv`, and `git remote -v` before creating commits or pushing.
- **Main-only development policy (2026-12-23)**: Perform all active development directly on `main` and push verified commits directly to `origin/main`; do not create additional feature branches or extra worktrees unless explicitly authorized by the researcher.
- Verify clean formatting with `git diff --check` (and `git diff --cached --check`) before committing.
- Create descriptive commits scoped to verified, eligible files only.
- **Never** force-push (`git push --force` / `--force-with-lease` over remote history) or overwrite unrelated work.
- If `git push` fails (e.g., network outage or authentication failure), preserve the local commit(s), record the pending push and exact error locally, and retry safely once connectivity or credentials are restored.

## 4. Recovery of Uncommitted and Unpushed Work

When resuming after an interruption, timeout, crash, or usage-limit stop:

- Inspect `git status -uall`, `git diff`, unpushed commits (`git log origin/main..HEAD`), external manifests (`C:/OSR-Training/acquisition/downloads/download_manifest.json`, `*.torrent_state.json`), and download/build logs before editing or overwriting anything.
- Verify any recovered uncommitted or unpushed code and tests independently before committing.
- **Defect-preservation rule**: Record any factual defects, limitations, or incomplete items found in recovered uncommitted or unpushed code truthfully in [`BUG_TRACKER.md`](BUG_TRACKER.md) and [`RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md) (and summarize blockers in [`PROJECT_STATUS.md`](PROJECT_STATUS.md)) rather than silently modifying recovered logic just to force passing tests.
- Distinguish clearly between incomplete downloads, allocated file sizes, verified downloaded bytes, and fully verified resources.

## 5. Reading Authoritative Project Documentation

Before starting implementation or audit work, read the authoritative documents for the task domain:

- [`AGENTS.md`](../AGENTS.md) — entry point, role, 11-step startup, precedence, compliance.
- [`AGENT_WORKFLOW.md`](AGENT_WORKFLOW.md) — permanent operational workflow rules.
- [`BUG_TRACKER.md`](BUG_TRACKER.md) — centralized project-wide bug, defect, and operational-constraint register.
- [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md) — frozen v1.3 preprocessing methodology (`C0 + D_adapt`), architectures, checkpoints, schemas, and reproducibility policy.
- [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) — approved 5-condition experimental design and pending-review boundaries.
- [`RESEARCH_DECISIONS.md`](RESEARCH_DECISIONS.md) — question-level evidence, limitations, alternatives, answers, recommendations and researcher-approved decision history.
- [`PROJECT_STATUS.md`](PROJECT_STATUS.md) — latest milestone state, measured results, blockers, and continuation commands.
- [`RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md) — latest point-in-time session recovery audit and task/byte matrix.
- [`DOWNLOADS.md`](DOWNLOADS.md) — acquisition plans, verified provider probes, PowerShell controls, and offline inventory gates.
- [`DATASET_CARD.md`](DATASET_CARD.md) — permanent dataset layouts, loader API, limitations, and usage constraints.
- [`configs/METADATA_SCHEMA.json`](../configs/METADATA_SCHEMA.json) — canonical Arrow schema `1.3.0` (`native_tight_rect_v1`, `preprocessing_version = "1.3"`, with `"1.2"`/`1.2.0` compatibility).

## 6. Researcher Authorization and Task Boundaries

- **Roles**: ChatGPT is responsible for research planning, literature review, scientific interpretation, methodological review, and recommending research decisions. The researcher approves final decisions. The agent is the implementation engineer responsible for implementing approved methodologies, executing code, verifying correctness, and documenting results.
- **Scope authority**: Repository instructions (`AGENTS.md`, `docs/AGENT_WORKFLOW.md`) define *how* work must be performed; **only the researcher's prompt** (together with explicit recorded approvals) authorizes *what* task scope may be executed.
- **Standing acquisition authorization**: On `2026-12-08`, the researcher authorized acquisition of all necessary ImageNet-1K ILSVRC2012 CLS-LOC inputs across phases (annotation-first without further phase approvals), excluding unrelated variants and the full ImageNet database.
- **Conflict escalation**: Do not silently introduce implementation assumptions or resolve specification conflicts on your own. Report unresolved specification conflicts to the researcher before changing methodology, parameters, or scope.
- **Hard boundaries**: Never accept terms, enroll in competitions, or purchase access on the researcher's behalf. Respect all provider access controls.

## 7. Preservation of Finalized Scientific Methodology

- Follow [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md) (currently v1.3) strictly without modifying finalized scientific decisions during coding, recovery, or refactoring:
  - Approved production foreground extraction policy: **`C0 + D_adapt`** (all HQ-SAM 2 raw foreground components retained intact with `filtered_mask == raw_mask` and zero DINOv2 during extraction; adaptive boundary dilation radii `0/1/2` by retained foreground area `A`; not `C2 + D0` or `C2 + D_adapt`).
  - Exact model architectures, pinned extraction checkpoint and SHA-256 hash (`sam2.1_hq_hiera_large.pt` at `03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05`; upstream `SysCV/sam-hq` `sam-hq2` at `e696978d60352dc9a26b12631cd91781502c6546`), zero DINOv2 instantiation or checkpoint dependency in active C0 extraction (preserving historical `vit_giant_patch14_dinov2.safetensors` on disk only for legacy C2 auditability and preserving `src/dinov3/` downstream recognition untouched), mathematical operations, execution order, preprocessing policies, geometric QC flags, duplicate/quarantine rules, metadata schema (`1.3.0` `native_tight_rect_v1` with `preprocessing_version = "1.3"`, plus historical `"1.2"`/`1.2.0` read compatibility), and reproducibility rules (`master_seed: 42`, SHA-256 seed derivation v1).
- Do **not** repeat model-selection benchmarks, threshold sweeps, or unapproved ablation studies.
- Do **not** implement or train experimental conditions marked pending review or outside the authorized task prompt (see [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md)).

## 8. Code Quality and Modular Implementation

- Write clean, modular, maintainable, and reproducible code under `src/`, `scripts/`, `configs/`, and `tests/`.
- Pin model checkpoints, upstream commit IDs, and package dependency versions (`requirements.txt`, [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md)).
- Preserve original data at all times; read eligible source images directly from archives where feasible and write outputs atomically (`atomic()` / temp-file + `fsync` + `os.replace()`).
- Never infer mask membership from nonzero RGB values; preserve genuinely black foreground pixels via `packbits_v1` masks.
- Avoid silent implementation assumptions, global mutable surprises, or bypassing integrity checks.

## 9. Software Testing and Regression Verification

- Run all applicable correctness checks for any touched or verified area:
  - Unit & integration suite: `python -m unittest discover -s tests -v` (using the project's pinned Python environment, e.g., `.\.venv\Scripts\python.exe`).
  - Smoke & restart idempotency: `python src/build.py --config $buildConfig --smoke` (preserving historical `smoke` and `smoke-v1.1` baselines).
  - Regression checks: `python scripts/regression.py`.
  - Storage & archive/inventory checks: `python src/build.py --config $buildConfig --estimate-storage`, `scripts/inventory_inputs.py`, `scripts/download_torrent.py verify`, `scripts/download_imagenet.py verify` (observing per-resource constraints when incomplete resources exist in `download_manifest.json`).
- Record exact commands executed and actual measured outputs (never fabricate or extrapolate results).
- Never modify recovered code, configs, or tests solely to force passing tests during an audit.

## 10. Dataset Integrity and Reproducibility

- Enforce `master_seed: 42` and canonical SHA-256 seed derivation v1 (`[42, operation, source_id, instance_id, run_id, epoch, stream]`); never use Python's built-in `hash()` for persistent seed derivation.
- Use one consistent RGB uint8 decode with `Image.verify()`, full decode, positive dimensions, explicit EXIF orientation projection, and libjpeg warning capture.
- Verify trusted reference digests (MD5/SHA-256), tar path safety (`_safe_member_filename`, rejecting `..`, absolute paths, drive colons, non-regular/non-dir members), and JPEG decodability (`verify_validation_archive()` for `ILSVRC2012_img_val.tar`: `50,000` unique IDs, `50,000/50,000` RGB JPEG decodes).
- Persist durable checkpoints in SQLite, validate PNG roundtrips and `packbits_v1` bit-packed masks against `configs/METADATA_SCHEMA.json` (`1.3.0` `native_tight_rect_v1`, with `1.2.0` read compatibility), stream to Zstandard Parquet, verify counts/checksums/masks before compacting SQLite, and quarantine confirmed cross-split duplicates rather than silently moving official splits.
- Preserve all historical baselines (`C:/OSR-Training/acquisition/external/ILSVRC2012_bbox_val_v3.tgz`, `C:/OSR-Training/acquisition/smoke`, `C:/OSR-Training/acquisition/smoke-v1.1`, `C:/OSR-Training/acquisition/smoke-v1.2`, `docs/smoke/*`, `docs/storage/*`).

## 11. Download Interruption and Recovery

- Use a standalone single-writer manager outside dataset and Git trees (a fresh C: acquisition root for new transfers) protected by non-blocking OS file lock `writer.lock`.
- Maintain atomic state via `download_manifest.json` and per-torrent `*.torrent_state.json` (with 16 MiB checkpoint batching, `flush()` + `os.fsync()`, and `os.replace()`).
- Enforce strict TLS (`require_tls: true`), approved provider/redirect allowlists (`configs/annotations.plan.json`, `configs/images.plan.json`), zero embedded credentials/query tokens, and exact `expected_bytes` / `maximum_bytes` caps.
- Require HTTP `206` Range + `If-Range` (`ETag` or `Last-Modified`) for HTTPS resumption, or per-piece SHA-1 verification (`verify_file_pieces` / `recheck`) for BEP-19 web-seed and download-only BEP-3 peer-wire transfers (`zero upload`).
- On restart, run `recheck` or `reconcile()` to verify committed chunks/pieces and isolate uncommitted tails (`<= CHECKPOINT_BYTES` orphan suffix) without discarding valid verified data.
- Preserve partials on hash mismatch, HTTP `416`, authorization expiry (`401`/`403`), or validator mismatch; never delete or overwrite valid partial files.

## 12. Researcher-Controlled Stopping

- On an explicit researcher stop request (or at an approved phase boundary):
  - Issue cooperative `stop` (touching `STOP` sentinel) if a managed transfer is active, or signal the manager and wait for clean exit and lock release.
  - Preserve all verified partials, manifests, logs, and checkpoints intact.
  - Document exact continuation commands and current state in [`PROJECT_STATUS.md`](PROJECT_STATUS.md) and [`DOWNLOADS.md`](DOWNLOADS.md).
  - Confirm exit cleanly and **wait for explicit researcher resume authorization**; never auto-relaunch a transfer or build after a researcher stop.

## 13. Long-Running Process Management

- **Windows job-object containment**: Detached `Start-Process` child processes spawned inside tool-runner subshells are terminated when the runner shell exits. Therefore, large transfers (`ILSVRC2012_img_train.tar`, `147.90 GB`) and long production builds must run in an **independent researcher-controlled PowerShell terminal** outside the agent subshell.
- Redirect stdout and stderr to timestamped log files under `C:/OSR-Training/acquisition/downloads/logs/` using `-u` (unbuffered Python output).
- Monitor active transfers using **lock-free** read-only `status` commands (`scripts/download_torrent.py status`, `scripts/download_imagenet.py status`) and stop them cooperatively via `stop` without colliding with `writer.lock`.
- Do not run global `download_imagenet.py verify` while any manifest resource has `status != "complete"` (it acquires `writer.lock` and raises `Unsafe("Incomplete resource")`); verify completed resources individually with `download_torrent.py verify --plan ... --torrent ... --expected-info-hash ...` or `inventory_inputs.py --verify-validation-archive ...`.

## 14. Incremental Checkpoints

Save changes, run applicable checks, review diffs (`git diff --check`), update [`PROJECT_STATUS.md`](PROJECT_STATUS.md) (with measured results, unverified work, and exact continuation steps), commit descriptively, push to `origin/main`, and verify the remote branch matches local `HEAD` at **every meaningful milestone** and before long transfers or substantial edits. Never wait for full task completion or a quota warning.

Checkpoint each of the following 9 milestones separately as reached:
1. **Authorization** (recording researcher approvals and policy updates)
2. **Transfer preparation** (plans, hardening, probes, config verification)
3. **Annotation acquisition** (devkit & XML archives verified and registered)
4. **Reconciliation** (complete XML/devkit inventory and storage capacity reconciliation)
5. **Image launch and verification** (validation archive completion/verification and training transfer initialization/launch)
6. **BBox completion** (`ImageNet-BBox` construction and verification)
7. **Foreground start** (`ImageNet-Instance-Foreground` launch and initial smoke/progress verification)
8. **Significant generation progress** (periodic intermediate production/checkpoint milestones)
9. **Final audit** (full manifests, duplicate disposition, QC summaries, and final reports)

Keep detailed sample-level state outside Git; publish aggregate evidence only; exclude partials, masks, large binary metadata, and sensitive local information.

## 15. AI Usage-Limit Interruption Recovery

- Checkpoint early and frequently so no verified work is stranded if an AI session hits usage limits, timeouts, or context resets.
- Persist all durable execution state externally (`C:/OSR-Training/acquisition/downloads/`, `C:/OSR-Training/acquisition/inventory/`, SQLite/Parquet checkpoints) and persist verified documentation/code milestones in Git.
- A fresh AI session must resume strictly from repository files, Git history, and verified disk state (Section 2), never from assumed prior chat memory.

## 16. Documentation Maintenance

### Mandatory `docs/PROJECT_STATUS.md` Schema (13 Required Fields)
Update [`PROJECT_STATUS.md`](PROJECT_STATUS.md) after every completed task or checkpoint (prepending the newest entry while preserving prior history) with all 13 fields:
1. Last updated date
2. Current research phase
3. Approved tasks
4. Completed implementation
5. Files created or modified
6. Commands executed
7. Actual measured results
8. Software verification status
9. Known errors and limitations
10. Pending implementation tasks
11. Research decisions requiring approval
12. Paths to supporting files
13. Relevant Git commit identifiers

### Mandatory Bug-Tracking Policy (`docs/BUG_TRACKER.md`)
All agents and contributors must follow this permanent defect-tracking workflow across the entire OSR project:
1. Read [`BUG_TRACKER.md`](BUG_TRACKER.md) before starting any implementation, verification, or audit task.
2. Immediately log any newly discovered defect, regression, or architectural anomaly as `Suspected` or `Confirmed` with exact reproduction evidence, affected file paths/modules, and `Severity` (`Critical`, `High`, `Medium`, `Low`) — never ignore, suppress, or silently patch around an issue without recording it.
3. Update status to `In progress` during active repairs, `Fixed — awaiting verification` immediately after code edits, and `Verified resolved` **only after** recorded targeted tests/verification commands prove resolution.
4. Never mark an issue `Verified resolved` without recorded verification proof; record explicit rationale for `Deferred` or `Closed — not a defect`, and keep [`PROJECT_STATUS.md`](PROJECT_STATUS.md) focused on milestones, measured results, and blockers rather than duplicating per-bug root-cause logs.

### Other Documentation Rules
- [`RESEARCH_DECISIONS.md`](RESEARCH_DECISIONS.md): Maintain the centralized research-question record whenever a question is investigated, answered or finalized. Give each stable ID a date, problem and motivation, research relevance, alternatives with comparative rationale, experiments and supporting evidence, quantitative results where available, selected solution or recommendation, limitations and open questions, and links to reports/commits. Use `Open`, `Under investigation`, `Answered` or `Approved`. Preserve superseded decisions. Mark approval only when the researcher explicitly authorizes it; distinguish measured experimental evidence from assumptions and untested hypotheses. Record the actual frozen specification or experimental scope in its authoritative document and link to it. Experimental evidence requires researcher approval before adoption. Do not claim a downstream OSR improvement before the corresponding approved training and evaluation establish it.
- [`BUG_TRACKER.md`](BUG_TRACKER.md): Maintain the centralized project-wide bug index and per-issue records using only factual, evidence-backed statuses and severities.
- [`CHANGELOG.md`](CHANGELOG.md): Add a concise chronological summary entry after every completed task/milestone.
- [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md): Update **only** when the researcher approves a new methodological decision; maintain version number and revision history; remove or replace superseded methodology instructions so the record remains unambiguous; never include pending work or future hypotheses.
- [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md): Maintain approved experimental conditions, hypotheses, controls, and pending-review markers without duplicating `IMPLEMENTATION_RECORD.md` or execution status.
- [`RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md): Record point-in-time session recovery, task status taxonomy, byte/allocation evidence, and recovered-code defects without altering recovered code to force test passes.

### Documentation Separation Matrix (Zero Competing Sources of Truth)

| File | Single Authoritative Responsibility | Excluded Content |
| --- | --- | --- |
| `AGENTS.md` | Concise entry point: role, repo identity, 11-step startup procedure (+ GitHub fallback & no-session-history rule), doc index, precedence, mandatory compliance. | Detailed operational manuals (→ `AGENT_WORKFLOW.md`), science specs (→ `IMPLEMENTATION_RECORD.md`), bug logs (→ `BUG_TRACKER.md`), status logs (→ `PROJECT_STATUS.md`). |
| `docs/AGENT_WORKFLOW.md` | Permanent operational rules, bug-tracking policy, and safeguards across all 20 workflow topics. | Scientific parameters (→ `IMPLEMENTATION_RECORD.md`), experimental conditions (→ `EXPERIMENT_PLAN.md`), current task logs (→ `PROJECT_STATUS.md`). |
| `docs/BUG_TRACKER.md` | Centralized project-wide bug, defect, and operational-constraint register (`Critical`/`High`/`Medium`/`Low`, 7 allowed statuses, reproduction & verification proof). | Milestone progress logs (→ `PROJECT_STATUS.md`), permanent workflow manuals (→ `AGENT_WORKFLOW.md`), science specs (→ `IMPLEMENTATION_RECORD.md`). |
| `docs/IMPLEMENTATION_RECORD.md` | Finalized v1.3 (`C0 + D_adapt`) preprocessing methodology, architectures, checkpoints, math, schema (`1.3.0`), and reproducibility policy. | Future work, pending tasks, experimental training conditions, operational logs. |
| `docs/EXPERIMENT_PLAN.md` | Approved 5-condition experimental plan (`E1`–`E5`), hypothesis, 6 comparisons, 10 controls, capacity/shortcut notes, diagnostic allowance, provenance preservation, pending-review markers. | Preprocessing pipeline implementation details (→ `IMPLEMENTATION_RECORD.md`), execution status (→ `PROJECT_STATUS.md`). |
| `docs/RESEARCH_DECISIONS.md` | Stable dated research-question record, alternative solutions and rationale, experimental findings and limitations, recommendations, approval provenance and open questions. | Authoritative finalized specs (→ `IMPLEMENTATION_RECORD.md`), experimental scope (→ `EXPERIMENT_PLAN.md`), software defect logs (→ `BUG_TRACKER.md`), task progress (→ `PROJECT_STATUS.md`). |
| `docs/PROJECT_STATUS.md` | Chronological milestone status with all 13 required fields, measured results, continuation steps, and commit IDs. | Detailed per-bug diagnostics (→ `BUG_TRACKER.md`), deep audit taxonomy (→ `RECOVERY_AUDIT.md`), permanent workflow rules (→ `AGENT_WORKFLOW.md`). |
| `docs/RECOVERY_AUDIT.md` | Point-in-time session recovery and Phase 2 audit with 6-label task matrix, download/byte/allocation distinction, test/archive outputs, and recovered-code defects. | General workflow rules, finalized science specs. |
| `docs/DOWNLOADS.md` | Acquisition plans, verified provider probes, exact PowerShell launch/status/stop/recheck/verify commands, and offline inventory instructions. | Experimental design, training workflow, historical changelog. |
| `docs/CHANGELOG.md` | Concise chronological summary of repository milestones and documentation/code changes. | Full test logs or operational manuals. |
| `docs/DATASET_CARD.md` | Dataset architecture, storage layout, loader API, limitations, and usage constraints for `ImageNet-BBox` and `ImageNet-Instance-Foreground`. | Download commands, workflow rules, training experimental conditions. |

## 17. GitHub Synchronization
### Hourly reports during approval-bound execution

The existing Windows task `OSR-Phase1-SigLIP2-Hourly` runs the deployed [monitor](../scripts/monitor_training.py) at the top of each hour and on user logon. Use the project virtual environment and the repository root. The live task uses the C: runtime copy at `C:/OSR-Training/phase1-siglip2/monitor.py`. Run `python -B scripts/monitor_training.py --preview` for a local preview or `--hourly` to publish. The scheduler ignores overlapping starts and the monitor holds a local OS lock.

During approved runs, preserve the exact training HEAD and use the same repository's temporary index to publish [JSON](training-progress.json) and [Markdown](training-progress.md) directly to GitHub main. A successful remote fetch and byte comparison verify the report. Keep the local checkout pinned until all training, recovery and evaluation checks finish. Inspect the remote changes before fast-forwarding local main and bind future approvals to the new revision. Never force-push. A pending publication is retried before the next report. A conflicting remote update requires reconciliation.

The monitor reads the canonical registry and queue, the live process tree, checkpoint pointers, verified registries and recorded training and evaluation metrics. It cannot start training. The separate supervisor and event observer own recovery. Missing measurements use `unavailable`. The monitor publishes aggregate metrics and hashes only. Local diagnostics and saved publication receipts stay outside Git.



After completing an approved task or checkpoint:
1. Update relevant documentation (`PROJECT_STATUS.md`, `CHANGELOG.md`, and any task-scoped docs).
2. Inspect `git status -uall` and `git diff`, and run `git diff --check` / `git diff --cached --check`.
3. Run applicable correctness tests and archive/integrity checks.
4. Confirm zero forbidden artifacts are staged (Section 18).
5. Create a descriptive Git commit.
6. Push to `origin main` (no force-push) and verify `git rev-parse HEAD` equals `git ls-remote origin refs/heads/main`.
7. Report the commit identifier and synchronization status (or preserve local commit and report exact network/auth blockers if synchronization fails).

## 18. Sensitive Data and Dataset Protection

**Never stage, commit, or push** any of the following to Git:
- Credentials, API keys, authentication tokens, `.env` / `.env.*` (except `.env.example`), `*.pem`, `*.key`, `credentials*.json`, `*.token`, or signed/tokenized URLs.
- Model weights or checkpoints (`*.pt`, `*.pth`, `*.safetensors`, `*.ckpt`, `*.onnx`, `weights/`, `checkpoints/`).
- ImageNet datasets, source archives, extracted JPEGs/PNGs, XML trees, or derivative datasets (`data/`, `datasets/`, `ImageNet*/`, `ILSVRC*/`, `*.zip`, `*.tar`, `*.tar.gz`, `*.tgz`).
- Partial downloads, torrent descriptors, or binary state/tables (`*.part`, `*.torrent`, `*.parquet`, `*.sqlite`, `*.sqlite*`, `*.npz`, `C:/OSR-Training/*`).
- Virtual environments, bytecode/test caches, or sensitive local user paths (`.venv/`, `venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.cache/`, `.mypy_cache/`, `.ruff_cache/`).

Publish only path-sanitized aggregate evidence in repository docs (`docs/smoke/*`, `docs/storage/*`, `results/`). Enforce `.gitignore` and explicit staging checks before every commit.

## 19. Token and Computational Efficiency

- Inspect targeted files, line ranges, and `git diff` / `git status` rather than dumping entire large binaries or logs unnecessarily.
- Reuse verified local archives, `.torrent` files, inventories, and cached complete downloads (`download_manifest.json`) rather than repeating verified transfers or checks.
- Run read-only probes (`status`, bounded metadata `HEAD`, `git diff --check`, targeted unit tests) before launching expensive full-archive scans or multi-hour runs.
- Respect Windows `tarfile` streaming (`tf.members.clear()`) and single-pass multi-digest hashing (`digests()`) so verification remains bounded in memory and I/O.

## 20. Final Task Reporting

Every final task report must state all observed outcomes truthfully from executed commands (never fabricated or assumed), including:
1. Task / previous task completion status and audit summary.
2. Recovered or newly created/modified implementation, configurations, and documentation.
3. Validation and training archive statuses (exact bytes, digests, piece counts, partial state, or completion state).
4. Software test and integrity verification results (exact commands, pass/fail counts, durations, exit codes).
5. Active background/download processes, lock state (`writer.lock`), and remaining disk capacity.
6. Remaining tasks, open defects, pending methodological reviews, and blockers.
7. Current Git commit SHA (`HEAD`).
8. GitHub synchronization status (`origin/main` SHA match or preserved local commit + blocker).
9. Direct references/links to authoritative Markdown files updated or relied upon.
10. Explicit confirmation of stop point / clean exit when stopping at a boundary.
