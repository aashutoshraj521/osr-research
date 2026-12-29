# OSR Research — Repository Entry Point

## Role

- **Implementation Engineer (Agent)**: Implements approved methodologies, executes code, verifies software correctness, audits state, and documents measured results.
- **Research Planner & Methodological Reviewer (ChatGPT)**: Handles research planning, literature review, scientific interpretation, methodological review, and recommendations.
- **Final Authority (Researcher)**: Approves final methodological decisions and authorizes task scope.

## Repository Identity

- **Single repository**: https://github.com/aashutoshraj521/osr-research (`osr-research`). Conduct all research, experiments, implementation, testing, training and documentation here on `main` using the project `.venv`.
- All local execution, datasets, checkpoints, logs, caches, temporary files, training and evaluation outputs must use C:. The canonical external workspace is C:/OSR-Training/. Use the verified study and acquisition copies there. Keep historical paths in signed evidence inert. For a new dataset, explicitly designate a fresh directory under C:/OSR-Training/builds/ in a local YAML copy. Protect the completed dataset. Never revive legacy scheduled actions or depend on another repository or volume.
- The approved production foreground extraction policy is **`C0 + D_adapt`** (preprocessing specification v1.3, zero DINOv2 during extraction), superseding historical `C2 + D_adapt` (v1.2) and experimental `C2 + D0`.

## Mandatory 11-Step Startup Procedure

Execute these steps in order at the start of every task and session before editing files or running mutating commands:

1. **Confirm repository identity**: Verify the working directory is `osr-research` (`git rev-parse --show-toplevel`, `git remote -v`).
2. **Inspect local Git state**: Run `git status -uall`, `git branch -vv`, and `git log -n 10 --oneline`.
3. **Check remote synchronization**: Run `git fetch origin` and compare `HEAD` against `origin/main`.
   - *GitHub-unavailable fallback*: If GitHub is temporarily unreachable, record the exact network/remote error, inspect local Git state against the last fetched refs without fabricating remote sync, proceed only with safe local verification/commits, and report the synchronization blocker.
4. **Inspect uncommitted and unpushed work**: Review any local modifications, untracked files, or unpushed commits before editing. Record discovered defects in [`docs/BUG_TRACKER.md`](docs/BUG_TRACKER.md) (and [`docs/RECOVERY_AUDIT.md`](docs/RECOVERY_AUDIT.md) during recovery audits) rather than silently altering recovered code to force passes.
5. **Read operational workflow**: Read `AGENTS.md` and [`docs/AGENT_WORKFLOW.md`](docs/AGENT_WORKFLOW.md).
6. **Read scientific & experimental boundaries**: Read [`docs/IMPLEMENTATION_RECORD.md`](docs/IMPLEMENTATION_RECORD.md) (frozen v1.3 `C0 + D_adapt` methodology), [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) (approved 5-condition scope and pending-review boundaries), and relevant research questions and decisions in [`docs/RESEARCH_DECISIONS.md`](docs/RESEARCH_DECISIONS.md).
7. **Read current state, bugs & acquisition context**: Read [`docs/BUG_TRACKER.md`](docs/BUG_TRACKER.md), [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md), [`docs/RECOVERY_AUDIT.md`](docs/RECOVERY_AUDIT.md), and [`docs/DOWNLOADS.md`](docs/DOWNLOADS.md).
8. **Inspect task-relevant code & configs**: Read relevant `configs/`, `src/`, `scripts/`, and `tests/` files for the requested scope.
9. **Inspect runtime & external disk state**: Check active Python processes (`Win32_Process`), `C:/OSR-Training/acquisition/downloads/writer.lock`, `Get-PSDrive C`, scheduled actions, runtime environment paths, and manifest/partial state without mutating healthy ongoing processes or data.
10. **Confirm prompt authorization**: Verify exact task scope solely from the researcher's prompt (plus recorded standing approvals); report any conflict before changing methodology or scope.
11. **Continuous adherence without session memory**: Maintain continuous adherence throughout the task **without relying on previous AI conversation history, account identity, or session memory** — treat repository files, Git history, and verified disk state as the sole ground truth.

## Authoritative Documentation Index

Each file holds a single authoritative responsibility (zero competing sources of truth):

| Document | Authoritative Responsibility |
| --- | --- |
| [`docs/AGENT_WORKFLOW.md`](docs/AGENT_WORKFLOW.md) | Consolidated 20-topic permanent operational rules, bug-tracking policy, verification/checkpoint/sync safeguards, and separation matrix. |
| [`docs/BUG_TRACKER.md`](docs/BUG_TRACKER.md) | Centralized project-wide bug, defect, and operational-constraint register (severities, statuses, root causes, and verification proof). |
| [`docs/IMPLEMENTATION_RECORD.md`](docs/IMPLEMENTATION_RECORD.md) | Frozen v1.3 preprocessing methodology (`C0 + D_adapt`, pinned HQ-SAM 2 checkpoint, zero DINOv2 extraction, math, QC, schema `1.3.0`, reproducibility, and recognition/scoring specs). Update only on researcher approval with version bump. |
| [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) | Approved 5-condition experimental design (`E1`–`E5`), hypothesis, 6 comparisons, 10 controls, and items pending final methodological review. |
| [`docs/RESEARCH_DECISIONS.md`](docs/RESEARCH_DECISIONS.md) | Stable research-question IDs, dated investigations, alternatives, evidence and measured results, recommendations, approvals, rationale and unresolved scientific questions. |
| [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) | Chronological milestone status (all 13 required fields), measured results, continuation steps, and Git commit IDs (referencing `BUG_TRACKER.md` for per-bug tracking). |
| [`docs/RECOVERY_AUDIT.md`](docs/RECOVERY_AUDIT.md) | Point-in-time session recovery and Phase 2 audit (6-label task matrix, 4-way byte/allocation table, test/archive evidence, defects). |
| [`docs/DOWNLOADS.md`](docs/DOWNLOADS.md) | Acquisition plans, provider probes, exact standalone PowerShell controls, and offline inventory gates. |
| [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) | `ImageNet-BBox` and `ImageNet-Instance-Foreground` storage layout, loader API, and limitations (`v1.3` `C0 + D_adapt` with `1.2.0`/`C2` compatibility). |
| [`docs/CHANGELOG.md`](docs/CHANGELOG.md) | Concise chronological summary of repository milestones and documentation/code changes. |
| [`configs/METADATA_SCHEMA.json`](configs/METADATA_SCHEMA.json) | Canonical Arrow schema `1.3.0` (`native_tight_rect_v1`, 85 fields, `preprocessing_version = "1.3"` `C0 + D_adapt` with `"1.2"`/`1.2.0` compatibility). |

## Instruction Precedence

1. **Researcher's explicit prompt** (plus recorded standing approvals) — authorizes *what* task scope to execute and approves any scientific or methodological change.
2. [`docs/IMPLEMENTATION_RECORD.md`](docs/IMPLEMENTATION_RECORD.md) — governs *finalized scientific methodology* (v1.3).
3. [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) — governs *approved experimental scope* and pending-review boundaries.
4. `AGENTS.md` + [`docs/AGENT_WORKFLOW.md`](docs/AGENT_WORKFLOW.md) — govern *how* all implementation, verification, safety, checkpointing, and GitHub synchronization must be performed.
5. [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) & [`docs/RECOVERY_AUDIT.md`](docs/RECOVERY_AUDIT.md) — record *current state and audit evidence*.

Report unresolved specification conflicts to the researcher before altering methodology, parameters, or scope.

`docs/RESEARCH_DECISIONS.md` records the history and evidence behind decisions. Methodological authority remains with the researcher's approval, `IMPLEMENTATION_RECORD.md` and `EXPERIMENT_PLAN.md`.

## Mandatory Compliance & Standing Authorization

- Every rule in `AGENTS.md` and [`docs/AGENT_WORKFLOW.md`](docs/AGENT_WORKFLOW.md) is mandatory across every milestone, checkpoint, and session.
- **Permanent bug-tracking policy**: Read [`docs/BUG_TRACKER.md`](docs/BUG_TRACKER.md) before starting any implementation or audit task; log newly discovered defects immediately as `Suspected` or `Confirmed` with exact reproduction evidence, file paths, and severity; update status to `In progress` -> `Fixed — awaiting verification` after code edits; mark `Verified resolved` **only after** recorded test/command verification passes (keeping [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) focused on milestones, measured results, and blockers).
- **Permanent research-decision policy**: Update [`docs/RESEARCH_DECISIONS.md`](docs/RESEARCH_DECISIONS.md) whenever a research question is investigated, answered or finalized. Record its stable ID, date, problem/relevance, alternatives, evidence and quantitative findings, rationale, limitations, open questions, status and supporting reports/commits. Distinguish experimental findings, untested hypotheses and explicit researcher approval. Preserve prior decisions and their provenance when superseded. Record final methodology and experimental scope in their authoritative documents.
- Never stage or commit datasets, partial downloads, `.torrent` files, model weights, credentials/tokens, or local caches.
- Never force-push or overwrite unrelated work; checkpoint incrementally before long transfers or substantial edits.
- **Main-only development policy (2026-12-23)**: All active development must take place directly on the `main` branch of `aashutoshraj521/osr-research`; do not create additional feature branches unless the researcher explicitly overrides this policy.
- **Standing CLS-LOC Acquisition Authorization (2026-12-08)**: The researcher authorized acquisition of all necessary ImageNet-1K ILSVRC2012 CLS-LOC inputs across phases (annotation-first, excluding unrelated variants and the full ImageNet database).
- Respect access controls; never accept terms, enroll, or pay on the researcher's behalf.
- On explicit stop or phase boundary, signal completion cleanly, preserve state and locks, document continuation steps, and wait for explicit resume authorization.
