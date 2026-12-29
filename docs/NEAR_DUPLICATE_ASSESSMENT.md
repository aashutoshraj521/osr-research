# Metadata-Only Investigation of `SOURCE_DUPLICATE_CANDIDATE` Flags

- **Date**: `2026-12-28`
- **Baseline**: commit `a20ff42`, `RD-022` / `BUG-024` provisional post-exclusion cohort (`413,896` sources / `492,358` instances, pre-XML check)
- **Inputs (read-only, zero hash recomputation, zero image decoding, zero recursive scans)**: `ImageNet-Instance-Foreground/quality_control/source_pairs.csv` (`1.54 MB`, matching `state.sqlite` `pairs` `(39536, 1808, 357)`), `ImageNet-BBox/metadata/source_manifest.parquet` (`3` cols), `splits/{train,validation}.csv`, and local `provisional_bug024_exclusion_evidence.json`. Elapsed `7.691s`; `HDD` disk time `0.00%` (Codex verification PIDs `58288`/`28384`/`42556` undisturbed).
- **Policy status**: Assessment only — **zero samples excluded**, approved `RD-022` exact-SHA-256 policy unchanged.

---

## 1. Confirmed Exact Duplicates vs Perceptual-Hash (`dHash`) Candidates

| Pair class (`source_pairs.csv`) | Total pairs | `d=0` | `d=1` | `d=2` | `d=3` | `d=4` | Disposition / status in post-`BUG-024` cohort |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Confirmed exact SHA-256, cross-split (`exact=1, quarantine=1`) | `357` | `357` | `0` | `0` | `0` | `0` | Quarantined in production (`0` active) |
| Confirmed exact SHA-256, within-split (`exact=1, quarantine=0`) | `1,451` | `1,451` | `0` | `0` | `0` | `0` | Excluded by `RD-022` / `BUG-024` patch (`0` surviving) |
| **Perceptual-hash candidate (`exact=0, quarantine=0`, unconfirmed)** | **`37,728`** | **`449`** | **`1,538`** | **`4,177`** | **`9,564`** | **`22,000`** | **Active / flagged only (`dHash` Hamming `≤ 4`)** |
| **Total** | **`39,536`** | **`1,808+449`** | **`1,538`** | **`4,177`** | **`9,564`** | **`22,000`** | Exact cohort survivors: **`0` pairs / `0` sources** |

- **Exact reconciliation with prior `SOURCE_DUPLICATE_CANDIDATE` count**: `8,322` active unique sources / **`9,421` active instances** appear in at least one pair (`exact=1` or `exact=0`), matching `SOURCE_DUPLICATE_CANDIDATE: 9,421` exactly. Excluding `BUG-024` exact-duplicate endpoints leaves `5,481` active unique sources / `6,293` instances in near-only (`exact=0`) pairs (`0` ineligible originals involved).

---

## 2. Near-Duplicate Candidate Pairs Crossing Provisional Cohort Boundaries (`exact=0`)

Both endpoints inside the provisional post-`BUG-024` cohort (`3,014` cross-boundary pairs total; `35` at `d=0` [`51` unique sources / `58` instances]; `110` at `d=1`):

| Boundary | Pairs | Unique sources | Instances | `d=0` | `d=1` | `d=2` | `d=3` | `d=4` | `same` / `diff` WNID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `known_train ↔ known_test` | `1,467` | `760` | `910` | `23` | `70` | `173` | `375` | `826` | `16 / 1,451` |
| `known_train ↔ known_validation` | `596` | `551` | `650` | `4` | `14` | `26` | `129` | `423` | `6 / 590` |
| `known_train ↔ unknown_validation` | `554` | `441` | `506` | `6` | `16` | `59` | `134` | `339` | `0 / 554` |
| `known_train ↔ unknown_test` | `299` | `290` | `344` | `2` | `8` | `28` | `72` | `189` | `0 / 299` (`63` adj, `236` dist) |
| `known_test ↔ unknown_validation` | `29` | `35` | `60` | `0` | `1` | `5` | `5` | `18` | `0 / 29` |
| `known_test ↔ known_validation` | `26` | `40` | `51` | `0` | `0` | `2` | `5` | `19` | `0 / 26` |
| `known_test ↔ unknown_test` | `18` | `25` | `35` | `0` | `0` | `3` | `3` | `12` | `0 / 18` (`3` adj, `15` dist) |
| `known_validation ↔ unknown_validation` | `12` | `17` | `36` | `0` | `0` | `1` | `4` | `7` | `0 / 12` |
| `unknown_test ↔ unknown_validation` | `8` | `12` | `14` | `0` | `1` | `1` | `3` | `3` | `0 / 8` (`2` adj, `6` dist) |
| `known_validation ↔ unknown_test` | `5` | `8` | `14` | `0` | `0` | `0` | `3` | `2` | `0 / 5` (`2` adj, `3` dist) |

- **Unique cohort sources touched (unions)**: `1,346` in `train ↔ eval`, `95` in `eval ↔ eval`, `645` in `known ↔ unknown`.
- **Within-partition near pairs (cohort-internal)**: `known_train ↔ known_train` `15,060` (`14,895` `diff_wnid`, `165` `same_wnid`; `162` at `d=0`), `known_test ↔ known_test` `39` (`39` `diff_wnid`), `unknown_validation ↔ unknown_validation` `5`, `unknown_test ↔ unknown_test` `4` (`2` adj↔dist), `known_validation ↔ known_validation` `3`.
- **Excluded / unused endpoint pairs** (not both in cohort): `known_train ↔ unused_train_unknown` `14,683`, `unused ↔ unused` `3,480`, `eval ↔ unused` `1,402`, `bug024_excluded` endpoints `28`, `prod_quarantined_or_empty` endpoints `10`.

---

## 3. Connected-Component Structure — Strong Evidence of `dHash` False-Positive Chaining

| Graph | Components | Sources | Max component | Top-5 sizes | Cross-partition | `train↔eval` | `eval↔eval` | `known↔unknown` |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| All cohort near (`d ≤ 4`) | `477` | `3,459` | **`1,912`** | `1912, 128, 88, 52, 45` | `116` | `113` | `14` | `34` |
| Cohort near (`d = 0` only) | `61` | `156` | **`12`** | `12, 6, 6, 5, 5` | **`16`** | **`16`** | **`0`** | **`5`** |

- **`d ≤ 4` is dominated by false-positive chaining**: `d=4` accounts for `58.3%` (`22,000 / 37,728`) of all near pairs, `>98%` of cohort-internal pairs carry unrelated WNIDs (`diff_wnid`), and a **single giant hub component holds `1,912` sources (`55.3%` of all sources in cohort near-duplicate components)**. This is characteristic of 64-bit `dHash` collisions on low-texture/uniform-background photographs rather than true duplicate scenes.
- **`d = 0` (`exact=0`) is tightly bounded**: Only `16` cross-partition components (`35` pairs, `51` unique sources, `58` instances; `0` `eval ↔ eval`, `5` `known ↔ unknown`), making post-migration inspection cheap and high-signal.

---

## 4. Potential OSR Evaluation Impact & Recommended Disposition

- **Impact**: If genuine resized/recompressed duplicates exist in `known_train ↔ known_test` (`23` `d=0`, `70` `d=1`) or `known_train ↔ unknown_test` (`2` `d=0`, `8` `d=1`), memorization could slightly raise closed-set/known acceptance or cause false-known acceptance on those few unknown probes. Worst-case exposure at `d=0` is tiny (`≤ 2` `unknown_test` pairs out of `9,904` sources; `≤ 23` `known_test` pairs out of `17,381` sources); at `d ≤ 4` the bulk is likely benign hash collisions, though unverified without pixels.
- **Recommended disposition (do NOT change `RD-022` or auto-exclude now)**:
  1. **Do not blanket-exclude `dHash ≤ 4` components** — would falsely discard unrelated classes via the `1,912`-source collision hub.
  2. **Post-migration targeted verification (Priority 1)**: Visually/pixel-inspect the **`35` `d=0` cross-boundary pairs (`51` sources)** (and optionally `110` `d=1` cross-boundary pairs) after Codex verification completes. Exclude **only confirmed resized/recompressed true duplicates** via a separately approved, versioned list.
  3. **Sensitivity reporting (Priority 2)**: Keep `d ∈ {2,3,4}` flagged rows active in the primary cohort and publish an evaluation sensitivity table omitting cross-boundary `SOURCE_DUPLICATE_CANDIDATE` eval samples alongside primary metrics to bound any worst-case residual inflation transparently.
- **Limitations**: `source_pairs.csv` does not include raw `dHash` hex values or visual verification; true-positive vs collision rates cannot be confirmed purely from existing metadata. XML unknown-object exposure checks remain pending.

---

## 5. Durable Local Preservation of `BUG-024` Patch

Copied and SHA-256 verified under Git-ignored `.cache/pending-patches/bug024/` (`SHA256SUMS.json`):
- `bug024_cohort_conflicting_exact_duplicates.patch` (`13,565` B, SHA-256 `cb6b4909d64ed936e00c00ee6513fb5722b68eecbe50445c4def0a0a836...` — full digest in `SHA256SUMS.json`)
- `test_bug024_cohort_exclusions.py` (`14,981` B, `6/6` tests PASS)
- `cohort.py.patched` (`30,501` B)
- `provisional_bug024_exclusion_evidence.json` (`1,010,617` B; file SHA-256 `976ede05...`, internal canonical `evidence_sha256` `329102ab6ee2629272c8201eaab3d5d5e119b90c2546b9f3cbcb2af79aee75f1`)
