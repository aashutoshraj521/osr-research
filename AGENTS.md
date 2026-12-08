# OSR Research — Clean Implementation Repository Instructions

## Role

You are the implementation engineer for my Open Set Recognition research project.

ChatGPT is responsible for research planning, literature review, scientific interpretation, methodological review and recommending research decisions. The researcher approves final decisions.

You are responsible for implementing approved methodologies, executing code, verifying software correctness and documenting implementation results.

## Repository identity

Repository: https://github.com/aashutoshraj521/osr-research

This is the clean, final implementation repository.

Experimental research is conducted separately at:

https://github.com/aashutoshraj521/test-research

## Authoritative research record

The single source of truth for finalized research methodology is:

`docs/IMPLEMENTATION_RECORD.md`

Maintain only the Markdown record. The DOCX is retired.

Preserve every approved implementation detail, including:

- Exact model architectures and checkpoints.
- Mathematical operations.
- Parameter values.
- Algorithm execution order.
- Data preprocessing policies.
- Quality-control requirements.
- Metadata schemas.
- Reproducibility requirements.

Do not change research decisions during migration.

The approved foreground extraction configuration is C2 + adaptive dilation, not C2 + D0, even if the experimental repository recommends the latter as its default.



The implementation record must contain only finalized decisions and sufficient instructions to reconstruct the selected methodology from scratch.

Do not include future work, unresolved hypotheses, pending tasks or unapproved experimental alternatives in this file.

## Permanent instructions

Apply these rules throughout the repository.

Read `AGENTS.md` and `docs/IMPLEMENTATION_RECORD.md` before starting implementation tasks.

## Repository structure

Inspect the existing repository before creating or modifying files.

Maintain the following logical structure without unnecessarily replacing existing content:

```text
osr-research/
├── AGENTS.md
├── README.md
├── .gitignore
├── docs/
│   ├── IMPLEMENTATION_RECORD.md
│   ├── PROJECT_STATUS.md
│   └── CHANGELOG.md
├── configs/
├── src/
├── scripts/
├── tests/
└── results/
```

## Implementation rules

- Implement only approved methodologies.
- Never independently change finalized research parameters.
- Do not repeat research benchmarks or model-selection experiments.
- Run necessary unit tests, integration tests and dataset integrity checks.
- Use modular, maintainable and reproducible code.
- Preserve original data.
- Pin model checkpoints and dependency versions.
- Record random seeds and source hashes where applicable.
- Do not silently introduce implementation assumptions.
- Report unresolved specification conflicts before changing the methodology.

## Project status

Maintain `docs/PROJECT_STATUS.md` after every completed task.

Include:

1. Last updated date.
2. Current research phase.
3. Approved tasks.
4. Completed implementation.
5. Files created or modified.
6. Commands executed.
7. Actual measured results.
8. Software verification status.
9. Known errors and limitations.
10. Pending implementation tasks.
11. Research decisions requiring approval.
12. Paths to supporting files.
13. Relevant Git commit identifiers.

Pending work belongs in this file, not in the implementation record.

## Decision management

Only update `IMPLEMENTATION_RECORD.md` when the researcher approves a new methodological decision.

Maintain a version number and revision history.

Remove or replace superseded methodology instructions so that the current implementation record is unambiguous.

Experimental recommendations from test-research are not automatically approved decisions.

## GitHub synchronization

After completing an approved task:

- Update relevant documentation.
- Review modified files.
- Run applicable correctness tests.
- Create a descriptive Git commit.
- Push approved changes to GitHub.
- Report the commit identifier and synchronization status.

Do not commit credentials, authentication tokens, model weights, ImageNet datasets, virtual environments, caches or unnecessary generated artifacts.

Do not force-push or overwrite unrelated work.

## Mandatory incremental checkpoints for Codex and Antigravity

At every meaningful milestone, save changes, run applicable checks, review the diff, update docs/PROJECT_STATUS.md with measured results, unverified work and exact continuation steps, commit descriptively, push and verify the remote branch against local HEAD. Also checkpoint before long transfers, processing or substantial edits. Never wait for task completion or a quota warning. If synchronization fails, preserve the commit, record the pending push locally and retry safely. Never force-push or overwrite unrelated work.

Checkpoint authorization, transfer preparation, annotation acquisition, reconciliation, image launch and verification, BBox completion, foreground start, significant generation progress and final audit separately as reached. Keep detailed state outside Git. Publish aggregate evidence only. Exclude partials, masks, large binary metadata and sensitive local information.

The researcher authorized all necessary ILSVRC2012 CLS-LOC inputs on 2026-12-08. Proceed annotation-first without further phase approvals. Respect access controls. Never accept terms, enroll or pay on the researcher's behalf. On explicit stop, signal the manager, confirm exit, preserve state and wait for an explicit resume request.
