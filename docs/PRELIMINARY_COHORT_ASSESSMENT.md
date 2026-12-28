# Preliminary Matched-Cohort Assessment (`cand_700k_100uv_200u`, RD-016)

- **Date**: `2026-12-28`
- **Dataset evaluated (read-only)**: `D:/OSR-Datasets-v1.3-c0` (`run_prod_c992530a1e9c`, schema `1.3.0`, preprocessing `1.3`, `C0 + D_adapt`)
- **Candidate manifest (unchanged, unapproved)**: [`docs/cand_700k_100uv_200u.json`](cand_700k_100uv_200u.json) (`approved: false`, `PROPOSED_PENDING_RESEARCHER_APPROVAL`, `master_seed: 42`, `strategy: branch_balanced_random`, `wordnet_dag_wu_palmer_quantiles_2tier_v1`, `class_lists_sha256: 46fb70a6799d4464c83b7eccc44dca4cb485ed1eef4549aa67616978026fa4d6`)
- **Scope & limits**: Single bounded, column-selective read-only pass over `metadata.parquet` (`19` metadata columns, zero `mask_packed` BLOBs, `use_threads=False`, Arrow CPU/IO threads = `2`, `57.907s`) plus `splits/{train,validation}.csv` (`2.909s`) and `metadata/class_mapping.json`; total `63.657s`. `D:` disk time was `0.00%–0.05%` before and `0.00%` after (zero material contention with Codex's NVMe verification). **Preliminary only**: XML unknown-class exposure checks were **not** executed (`check_xml_unknown_exposure`), and no cohort CSV, bucket bank, noise atlas, or approval receipt was written.

---

## 1. Class Partition Assessment (`700 / 100 / 200` with `100` adjacent / `100` distant)

### Production Active Availability by Candidate Role and Official Split

| Candidate role | Official split | Classes (active / expected) | Master sources | Active sources (min / med / max / max:min) | Master instances | Active instances (min / med / max / max:min / CV) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `known` | `train` | `700 / 700` | `366,531` | `366,286` (`100` / `519.0` / `1,192` / `11.92`) | `414,980` | `414,677` (`100` / `574.5` / `1,278` / `12.78` / `0.2614`) |
| `known` | `validation` | `700 / 700` | `34,958` | `34,682` (`40` / `50.0` / `50` / `1.25`) | `56,143` | `55,742` (`43` / `66.0` / `264` / `6.14` / `0.4579`) |
| `proxy_unknown` | `train` (unused) | `100 / 100` | `55,473` | `55,442` (`200` / `542.5` / `1,258` / `6.29`) | `63,403` | `63,358` (`220` / `606.5` / `1,404` / `6.382` / `0.2659`) |
| `proxy_unknown` | `validation` | `100 / 100` | `4,990` | `4,969` (`45` / `50.0` / `50` / `1.111`) | `8,591` | `8,556` (`50` / `68.5` / `240` / `4.80` / `0.4552`) |
| `unknown_test` (all) | `train` (unused) | `200 / 200` | `101,111` | `101,026` (`91` / `506.5` / `1,088` / `11.956`) | `113,831` | `113,731` (`92` / `565.5` / `1,255` / `13.641` / `0.2943`) |
| `unknown_test` (all) | `validation` | `200 / 200` | `9,973` | `9,917` (`41` / `50.0` / `50` / `1.22`) | `15,630` | `15,558` (`47` / `66.0` / `261` / `5.553` / `0.4306`) |
| `unknown_test` (adjacent) | `train` (unused) | `100 / 100` | `48,453` | `48,412` (`91` / `500.5` / `1,088` / `11.956`) | `54,017` | `53,973` (`92` / `541.5` / `1,255` / `13.641` / `0.3680`) |
| `unknown_test` (adjacent) | `validation` | `100 / 100` | `4,986` | `4,951` (`41` / `50.0` / `50` / `1.22`) | `7,179` | `7,140` (`48` / `63.0` / `162` / `3.375` / `0.3336`) |
| `unknown_test` (distant) | `train` (unused) | `100 / 100` | `52,658` | `52,614` (`137` / `514.5` / `802` / `5.854`) | `59,814` | `59,758` (`144` / `584.5` / `961` / `6.674` / `0.2041`) |
| `unknown_test` (distant) | `validation` | `100 / 100` | `4,987` | `4,966` (`42` / `50.0` / `50` / `1.19`) | `8,451` | `8,418` (`47` / `70.5` / `261` / `5.553` / `0.4745`) |

- **Totals**: Master `672,578` instances across `573,036` sources → Active `671,622` instances (`591,766` train, `79,856` validation) across `572,322` unique sources (`522,754` train, `49,568` validation); **`0` missing classes** in any role or split.
- **Lowest/highest `known_train` active classes**: sources min `100` (`n02110627`) / max `1,192` (`n04467665`), p10–p90 `428.0–649.1`; instances min `100` (`n02110627`) / max `1,278` (`n02108089`), p10–p90 `455.0–787.4`.
- **Lowest `known:validation` active classes**: sources min `40` (`n01682714`), `n03447721`/`n03710721`/`n03773504`/`n13133613` at `41`; instances min `43` (`n01682714`).

### Projected 50/50 Source-Grouped Cohort (Pre-XML-Check, Pre-`BUG-024` Resolution)

Using `src/experiments/cohort.py::_assign_source_groups()` (`cohort_version="cohort_v1"`, `stream="known_official_val"`, `master_seed=42`, **before** XML unknown-class filtering and **before** resolving `BUG-024` exact SHA-256 duplicates):

| Cohort partition | Coverage | Active sources (min / med / max / max:min) | Active instances (min / med / max / max:min / CV) | Multi-inst. sources (max/src) |
| --- | ---: | --- | --- | ---: |
| `known_train` | `700 / 700` | `366,286` (`100` / `519.0` / `1,192` / `11.92`) | `414,677` (`100` / `574.5` / `1,278` / `12.78` / `0.2614`) | `34,560` (`12`) |
| `known_validation` | `700 / 700` | `17,279` (`20` / `25.0` / `25` / `1.25`) | `27,607` (`22` / `33.0` / `132` / `6.00` / `0.4579`) | `4,007` (`20`) |
| `known_test` | `700 / 700` | `17,403` (`20` / `25.0` / `25` / `1.25`) | `28,135` (`21` / `33.0` / `150` / `7.143` / `0.4978`) | `4,064` (`20`) |
| `unknown_validation` | `100 / 100` | `4,969` (`45` / `50.0` / `50` / `1.111`) | `8,556` (`50` / `68.5` / `240` / `4.80` / `0.4552`) | `1,265` (`20`) |
| `unknown_test` (all) | `200 / 200` | `9,917` (`41` / `50.0` / `50` / `1.22`) | `15,558` (`47` / `66.0` / `261` / `5.553` / `0.4306`) | `2,283` (`20`) |

*(Unused active official-`train` rows for unknown roles total `156,468` sources / `177,089` instances: `55,442` / `63,358` `proxy_unknown`, `48,412` / `53,973` adjacent, `52,614` / `59,758` distant.)*

### Effect of Input-Audit & Production Exclusions vs Candidate Pre-Extraction Estimate

`cand_700k_100uv_200u.json` summarizes pre-audit `inventory/class_distribution.csv` counts (`523,966` train / `50,000` val). Decomposing total deltas into (a) input-audit exclusions (pre-audit → master) and (b) production dispositions (master → active):

| Subset | Candidate XML estimate | Production master | Audit delta | Production active | Disposition delta | Total delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `known_train` sources | `367,135` | `366,531` | `−604` | `366,286` | `−245` | `−849` |
| `known_train` instances | `415,656` | `414,980` | `−676` | `414,677` | `−303` | `−979` |
| `known` official `validation` sources | `35,000` | `34,958` | `−42` | `34,682` | `−276` | `−318` |
| `unknown_validation` sources | `5,000` | `4,990` | `−10` | `4,969` | `−21` | `−31` |
| `unknown_test` sources | `10,000` | `9,973` | `−27` | `9,917` | `−56` | `−83` |

Production disposition exclusions across all `672,578` master rows (`956` excluded instances, `714` completely lost sources):
- **`REJECTED` (`EMPTY_MASK`)**: `4` instances / `4` sources (`3` `known:train`, `1` `unknown_test_distant:train`).
- **`duplicate` (confirmed redundant box)**: `23` instances (`12` `known:train`, `3` `known:validation`, `7` `proxy_unknown:train`, `1` `unknown_test_distant:validation`).
- **`quarantine` (cross-split exact duplicate cluster)**: `929` instances (`288` `known:train`, `398` `known:validation`, `38` `proxy_unknown:train`, `35` `proxy_unknown:validation`, `44` `unknown_test_adjacent:train`, `39` `unknown_test_adjacent:validation`, `55` `unknown_test_distant:train`, `32` `unknown_test_distant:validation`).

---

## 2. Preliminary `prepare_cohort.py` / `cohort.py` Compatibility Audit

| Check | Measured result | Status |
| --- | --- | --- |
| Candidate manifest validation (`require_approved=False`, canonical `class_mapping.json`) | `valid: true`, `1,000` `n########` keys, `700/100/200`, `100/100` tiers, digest match | Pass (`approved: false` still gates real run) |
| Duplicate `instance_id` (master / active / split CSVs) & duplicate active `(source_image_id, box_idx)` | `0` / `0` / `0` / `0` | Pass |
| `splits/{train,validation}.csv` vs `metadata.parquet` active rows (`source_split`, `wnid`, `image` ↔ `final_image_path`) | `0` mismatches, `0` CSV-only orphans, `0` Parquet-only orphans (`671,622` exact) | Pass |
| `source_split`, WNID validity, 64-hex SHA-256 (`source`/`final`/`xml`), root-relative paths, per-source provenance | `0` invalid / `0` conflicts | Pass |
| Active `source_image_id` crossing official splits or conflicting WNID | `0` / `0` | Pass |
| Cross-split exact `source_image_sha256` duplicates (`train` vs `validation`) | Master `353` groups (`diff_wnid`) → **Active `0`** (100% quarantined) | Pass |
| **Within-split exact `source_image_sha256` duplicates (ACTIVE, unquarantined)** | **`1,421` groups (`2,855` active sources, `3,143` active instances; 100% `diff_wnid`)** — `1,392` within `train`, `29` within `validation` | **BLOCKER ([`BUG-024`](BUG_TRACKER.md))** |
| Active QC flags retained in `FLAGGED_FOR_REVIEW` (`414,860` rows; `PASS` `256,762` rows) | `DUPLICATE_BOX`: `15,344`, `SOURCE_DUPLICATE_CANDIDATE`: `9,421`, `CORRUPT_JPEG_DECODE`: `1`, `LOW_PRED_IOU`: `19,981`, `POSSIBLE_OCCLUSION`: `288,463`, `TRUNCATED`: `259,911`, `SMALL_COMPONENT`: `207,827` | Non-blocking (review/sensitivity) |
| `known_train` XML unknown-class exposure scan (`check_xml_unknown_exposure`) | **Not executed** in this lightweight pass | Deferred to final `prepare_cohort.py` run |

### Critical Finding: [`BUG-024`](BUG_TRACKER.md) — `1,421` Active Within-Split Exact SHA-256 Duplicate Groups

Production properly quarantined all `353` cross-split exact SHA-256 duplicate clusters, but **did not quarantine within-split exact SHA-256 duplicates** (`IMPLEMENTATION_RECORD.md` §06). Every single active exact-SHA-256 duplicate group has **conflicting WNIDs (`diff_wnid`)**:

- **Within official `train`: `1,392` groups**:
  - `586` `known`-only (different known WNIDs sharing identical image bytes).
  - `718` `known + unused official-train unknown` (`227` `known+proxy_unknown`, `203` `known+adjacent`, `285` `known+distant`, `3` `known+adjacent+distant`).
  - `88` unknown-only (`5` `proxy_unknown`, `10` `proxy_unknown+adjacent`, `37` `proxy_unknown+distant`, `28` `adjacent`, `4` `adjacent+distant`, `4` `distant`).
- **Within official `validation`: `29` groups**:
  - `15` `known`-only, `2` `known+proxy_unknown`, `4` `known+adjacent`, `6` `known+distant`, `1` `proxy_unknown+adjacent`, `1` `adjacent`-only.
  - **`19` of these `29` groups cross projected 50/50 downstream evaluation partitions**: `6` `known_test+known_validation`, `5` `known_test+unknown_test`, `2` `known_test+unknown_validation`, `5` `known_validation+unknown_test`, `1` `unknown_test+unknown_validation`.
- **Direct failure impact**:
  1. `src/experiments/cohort.py:282-291` scans `sha_to_sources` across **all** active rows (including unused official-train unknown classes) and unconditionally raises `ValueError("Found 1421 exact-duplicate source SHA-256 digest(s) spanning multiple active source IDs; quarantine duplicates before cohort construction")`.
  2. Even if unused official-train unknown rows were excluded beforehand, the **`19` cross-partition `validation` groups** represent exact-byte evaluation leakage and trigger `src/standard_vit/data.py:181-182` `paired_samples()` `ValueError("An identical source digest crosses downstream partitions")`.
- **Recommended correction (requires researcher methodological decision — do NOT mutate production datasets)**:
  1. Decide an explicit duplicate-disposition policy for **cohort construction** (keep immutable `ImageNet-BBox`/`ImageNet-Instance-Foreground` untouched!):
     - *Conservative recommended option*: exclude all exact-SHA-256-colliding source groups whose members conflict across **any** active cohort partition or carry conflicting WNIDs inside `known_train` (recording exact excluded IDs/hashes in `cohort_report.json` and verifying class coverage remains `700/100/200` — note losing at most ~`2`–`10` validation images in affected classes stays well above `20` per split).
     - Also explicitly confirm disposition of the `718` `known_train` images that byte-match unused official-train unknown-class images (exclude them from `known_train` to prevent label-ambiguous/class-overlap exposure, vs ignore unused official-train rows).
  2. Implement the approved exclusion list/predicate inside `src/experiments/cohort.py` (with tests) after Codex verification completes and the researcher approves the policy; also keep `src/standard_vit/data.py`'s fail-closed `digest_partition` guard intact.

---

## 3. Exact Downstream Execution Sequence (After Verification, `BUG-024`, and Approvals)

**Do NOT run any command below until**: (1) Codex completes migration verification and `C:/OSR-Training/v1.3-c0/relocation_receipt.json` is published/verified (`BUG-018`), (2) `BUG-024` policy is approved and implemented, and (3) `RD-016` class manifest is approved (`approved: true`). All six architectures, five conditions (`E1`–`E5`), two datasets, and `30` primary runs (`master_seed: 42`, `initial_repeats: 1`) remain preserved.

Standard process-specific environment (PowerShell, no global changes):

```powershell
$py = 'C:\Users\Aashutosh Raj\Desktop\test research\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'src;.cache/osr-deps;.cache/siglip2-deps;.cache/siglip2-transitive'
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'; $env:HF_HUB_DISABLE_TELEMETRY = '1'
$study = 'C:/OSR-Training/study'
$bbox = 'C:/OSR-Training/v1.3-c0/ImageNet-BBox'
$fg = 'C:/OSR-Training/v1.3-c0/ImageNet-Instance-Foreground'
$split = "$study/class-split-approved.json"
$data = "$study/dataset.json"
$receipt = "$study/dataset-receipt.json"
$assets = "$study/common-assets"
```

1. **Construct final matched cohort (includes full `known_train` XML unknown-class check)**:
   ```powershell
   & $py -B scripts/prepare_cohort.py `
       --bbox-root $bbox --foreground-root $fg --class-split $split `
       --cohort-version cohort_v1 --exposure-policy repeat_per_instance `
       --known-eval-source-policy split_official_val --known-val-fraction 0.5 `
       --output-cohort "$study/cohort.csv" --output-report "$study/cohort-report.json"
   ```
   *Required inputs*: verified relocated `ImageNet-BBox` + `ImageNet-Instance-Foreground`, approved `class-split-approved.json` (`approved: true`), `BUG-024` resolution.

2. **Create `C:/OSR-Training/study/dataset.json` and validate canonical data receipt**:
   Include `bbox_root`, `foreground_root`, `acquisition_root: "C:/OSR-Training/acquisition"`, `production_config: "C:/OSR-Training/study/osr_c0_v13.yaml"`, `relocation_evidence`, `relocation_evidence_sha256`, `class_split`, `cohort`, `sampling: "matched_instance_exposures"`, `selection_condition`, then run:
   ```powershell
   & $py -B scripts/validate_training_data.py --data $data --receipt $receipt
   ```
   *(Streams all 5 archives against MD5/SHA-256 and checks `relocation_evidence`, schemas, class mappings, active membership, XML unknown-exposure, and `digest_partition`.)*

3. **Fit and freeze common bucket bank strictly on approved `known_train` (NOT all 1,000 classes)**:
   `scripts/analyze_resnet50_buckets.py freeze` explicitly filters `rows = [row for row in cohort.samples if row.partition == "known_train"]` (`lines 129–130`). Do **not** use `train_eligible_{sources,boxes}.parquet` (which contain all 1,000 classes) to fit the final bank.
   ```powershell
   New-Item -ItemType Directory -Force $assets | Out-Null
   & $py -B scripts/analyze_resnet50_buckets.py freeze `
       --data $data --receipt $receipt `
       --approval "$assets/bucket-freeze-approval.json" --approval-sha256 '<RESEARCHER_FREEZE_SHA256>' `
       --measurements "$assets/bucket-measurements.json" `
       --output "$assets/bucket-bank.json"
   $bankSha = (Get-FileHash "$assets/bucket-bank.json" -Algorithm SHA256).Hash.ToLower()
   ```
   *Required inputs*: `$data`, `$receipt`, researcher-approved `bucket-freeze-approval.json` (+ SHA-256, binding `batch_schedule` / `accumulation` / `batch_size` / `minimum_gain` / `minimum_utilization`).

4. **Generate and verify lossless `E5` class noise atlas** (bound to frozen bank SHA-256 and `known_train` WNIDs, `master_seed: 42`, `noise_version: "v2"`):
   ```powershell
   & $py -B scripts/analyze_resnet50_buckets.py atlases `
       --data $data --receipt $receipt `
       --bank "$assets/bucket-bank.json" --bank-sha256 $bankSha `
       --output "$assets/noise-atlas"
   $atlasManifest = "$assets/noise-atlas/manifest.json"
   $atlasSha = (Get-FileHash $atlasManifest -Algorithm SHA256).Hash.ToLower()
   & $py -B scripts/analyze_resnet50_buckets.py verify-atlas `
       --data $data --receipt $receipt `
       --bank "$assets/bucket-bank.json" --bank-sha256 $bankSha `
       --atlas $atlasManifest --atlas-sha256 $atlasSha `
       --output "$assets/noise-atlas-verify.json"
   ```

5. **Downstream study orchestration (all 6 architectures × `E1`–`E5` = 30 runs, 60 primary eval cells)**:
   - Validate recipes/readiness (`scripts/check_resnet50_readiness.py`, `scripts/run_study.py --validate`, stage-specific approvals per [`PRODUCTION_APPROVAL.md`](PRODUCTION_APPROVAL.md), final `final-model-registry.json`).
   - Run training via `scripts/run_study.py` and common evaluation via `scripts/evaluate_study.py --bucket-bank "$assets/bucket-bank.json"` (never skipping common bucket-bank binding).

---

## 4. Evidence Needed for Final `cand_700k_100uv_200u` Approval & Next Actions

Before setting `approved: true` on the class manifest, the researcher should review and decide:
1. **`BUG-024` duplicate-label policy** (highest priority): disposition of the `1,392` active within-`train` (`586` `known`-only, `718` `known+unused_train_unknown`, `88` unknown-only) and `29` active within-`validation` (`19` cross-partition) exact-SHA-256 `diff_wnid` groups.
2. **Class imbalance acceptance**: `known_train` active max:min ratio is `11.92×` (sources, `100`–`1,192`) / `12.78×` (instances, `100`–`1,278`), largely reflecting dog-breed XML eligibility exclusions (`n02110627` at `100`).
3. **Final `known_train` XML unknown-object exposure count** (measured during `scripts/prepare_cohort.py` once `BUG-024` and approval allow running it).
4. **QC-flag retention awareness**: `FLAGGED_FOR_REVIEW` covers `61.77%` of active rows (`DUPLICATE_BOX`: `15,344`, `SOURCE_DUPLICATE_CANDIDATE`: `9,421`, `CORRUPT_JPEG_DECODE`: `1`); confirm whether `FLAGGED_FOR_REVIEW` remains active (default policy) with downstream sensitivity stratification.
5. **WordNet caveat & exact class-list digest**: confirm `class_lists_sha256: 46fb70a6799d4464c83b7eccc44dca4cb485ed1eef4549aa67616978026fa4d6` and that WordNet taxonomic proximity is acceptable as the pre-specified difficulty axis.

### Tasks That Can Proceed Immediately After Migration Verification & Researcher Approval

1. Publish/verify `C:/OSR-Training/v1.3-c0/relocation_receipt.json` (`BUG-018`) and resolve deferred `BUG-023` overridable `D:` default sites.
2. Implement the researcher-approved `BUG-024` within-split exact-SHA-256 duplicate disposition in `src/experiments/cohort.py` (with unit tests).
3. Run `scripts/prepare_cohort.py` (with full XML unknown-exposure check) and `scripts/validate_training_data.py` on `C:/OSR-Training/`.
4. Run `scripts/analyze_resnet50_buckets.py freeze` (strictly on `known_train`), then `atlases` and `verify-atlas`.
5. Execute approved stage-wise batch calibration (`RD-021`) and pilot recipes (`RD-014`) before authorizing the `30` primary runs.
