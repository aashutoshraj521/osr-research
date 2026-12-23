# ImageNet-1K Known/Unknown Class Partition & Semantic Difficulty Recommendation

- **Status**: **Methodology approved; exact manifest identity pending researcher sign-off.**
- **Date**: 2026-12-23
- **Master seed**: `42` (SHA-256 seed derivation v1 via `src/standard_vit/repro.py::seed`)
- **Tooling**: [`src/experiments/partition.py`](../src/experiments/partition.py), [`scripts/prepare_class_partition.py`](../scripts/prepare_class_partition.py)
- **Data inputs inspected (read-only)**: Official ILSVRC2012 `D:/OSR-Datasets/devkit/data/meta.mat` (`1,860` WordNet synsets: `1,000` leaf classes + `860` internal hypernyms, rooted at `n00001740 entity`, max `3` parents per node) and audited pre-extraction eligibility summary `D:/OSR-Datasets/inventory/class_distribution.csv` (`train_images`: min `91`, p10 `426`, median `520`, p90 `651`, max `1,268`; `train_boxes`: min `92`, p10 `454`, median `577`, p90 `792`, max `1,418`; `val_images`: exactly `50` per class across all `1,000` WNIDs).

> [!WARNING]
> **WordNet proximity is NOT visual similarity.** Taxonomic similarity in the ILSVRC2012 WordNet DAG (Wu-Palmer similarity, LCA depth, shortest path length) reflects lexical/ontological hierarchy only. Visually similar classes in distant subtrees (e.g., shape/texture look-alikes) and visually distinct sibling breeds both occur. Semantic difficulty strata computed from WordNet must be reported as **taxonomic semantic difficulty**, never equated with visual difficulty.

> [!NOTE]
> Counts from `inventory/class_distribution.csv` reflect pre-extraction XML eligibility (`523,115` train / `49,921` validation originals). Final accepted sample counts after C0 empty-mask rejection, duplicate suppression, quarantine, and `known_train` XML unknown-object filtering will be computed by `scripts/prepare_cohort.py` only once the production build completes and verifies.

---

## 1. Candidate Partition Comparison (`strategy = branch_balanced_random`, `master_seed = 42`, 2-tier difficulty)

All candidates assign classes proportionally per WordNet branch (`branch_depth = 4`, largest-remainder rounding) so large subtrees (notably the `118` domestic dog synsets under `n02084071`) are evenly represented across partitions. No model predictions or final test-set performance metrics are ever used.

| Candidate | Known (`K`) | Proxy-unknown val (`U_val`) | Unknown test (`U_test`) | Adjacent / Distant (`U_test`) | Adj WuP (min/med/max) | Dist WuP (min/med/max) | Dog synsets (`K`/`U_val`/`U_test`) | Known train images (total; min/med/max; ratio) | Known train boxes (total; min/med/max; ratio) | `U_val` / `U_test` val imgs | `class_lists_sha256` |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: | --- |
| `cand_800k_0uv_200u` | 800 | 0 | 200 | 100 / 100 | 0.8889 / 0.9000 / 0.9375 | 0.1667 / 0.8360 / 0.8889 | 95 / 0 / 23 | 419,496; 91 / 521.5 / 1,268; 13.934× | 475,169; 92 / 579.0 / 1,418; 15.413× | 0 / 10,000 | `093f2570...a7319` |
| **`cand_700k_100uv_200u`** | **700** | **100** | **200** | **100 / 100** | **0.8800 / 0.9062 / 0.9375** | **0.4000 / 0.8333 / 0.8800** | **81 / 7 / 30** | **367,135; 100 / 520.0 / 1,192; 11.920×** | **415,656; 100 / 576.0 / 1,280; 12.800×** | **5,000 / 10,000** | `46fb70a6...a4d6` |
| `cand_600k_100uv_300u` | 600 | 100 | 300 | 150 / 150 | 0.8750 / 0.9016 / 0.9375 | 0.5333 / 0.8235 / 0.8750 | 77 / 11 / 30 | 315,726; 91 / 522.5 / 1,268; 13.934× | 357,004; 92 / 577.5 / 1,418; 15.413× | 5,000 / 15,000 | `631f2963...6d4a` |
| `cand_500k_100uv_400u` | 500 | 100 | 400 | 200 / 200 | 0.8750 / 0.9000 / 0.9375 | 0.4000 / 0.8235 / 0.8750 | 60 / 13 / 45 | 262,432; 91 / 524.0 / 1,196; 13.143× | 296,309; 92 / 578.0 / 1,309; 14.228× | 5,000 / 20,000 | `0d710f6f...190d` |
| `cand_800k_50uv_150u` | 800 | 50 | 150 | 75 / 75 | 0.8889 / 0.9091 / 0.9333 | 0.5714 / 0.8421 / 0.8889 | 94 / 5 / 19 | 420,725; 91 / 525.0 / 1,268; 13.934× | 477,786; 92 / 579.0 / 1,418; 15.413× | 2,500 / 7,500 | `e0a38b94...5417` |

*(Note: 3-tier variant for `cand_700k_100uv_200u` produces `67` `semantically_adjacent` [WuP `0.9000–0.9375`, median `0.9091`], `67` `semantically_intermediate` [WuP `0.8571–0.8800`], and `66` `semantically_distant` [WuP `0.4000–0.8571`, median `0.8235`], `class_lists_sha256 = 7612126540032d34b3a28205146e9c74ed7ea9e1955242fed1a042b214fd413a`.)*

*(Full exact `cand_800k_50uv_150u` digest from DAG-safe run: `e0a38b946afe1b800097e8ba719232272f41588531c4a8ba9a17b8d4913b5417`.)*

---

## 2. Approved recommendation and historical rationale

### Recommended starting candidate: **`700 known / 100 proxy-unknown val / 200 unknown test`** (`branch_balanced_random`, 2-tier or 3-tier taxonomic difficulty)

1. **Independent proxy-unknown validation (`U_val = 100`, `5,000` val images)**: Unlike `800 / 0 / 200`, dedicating `100` disjoint unknown classes solely to optimizer-pilot selection (`adaptive` vs `fixed` ResNet-50, AdamW pilot calibration) keeps `unknown_test` (`200` classes, `10,000` images) **strictly untouched** for final reporting.
2. **Sufficient semantic breadth & compute balance (`K = 700`)**: Retains `70%` of ImageNet-1K classes (`~367k` pre-extraction train images / `~416k` boxes) for strong scratch representation learning across ResNet-50, ViT-B/16, Hiera, ConvNeXt V2, and DINOv3 while giving a tighter known-class imbalance ratio (`11.92×` images / `12.80×` boxes) than the other candidates (excluding dog-breed-heavy extrema by chance).
3. **Statistical power on `unknown_test` (`200` classes, `100` adjacent + `100` distant)**: `10,000` held-out unknown images (50 per class, zero class imbalance) supports source-cluster bootstrap confidence intervals for `AUROC`, `AUOSCR`, and `TNR@95TPR` overall and per taxonomic stratum.
4. **Known validation vs known test**: Use official `validation` (`50` images/class × `700` = `35,000` pre-extraction images) split 50/50 by `source_image_id` into `known_validation` (`~17,500` images, `25`/class) and `known_test` (`~17,500` images, `25`/class), keeping `known_train` strictly from official `train` (`source_split == "train"`). This avoids depleting scratch training data while preserving clean source-level separation and `50/50` symmetry across official validation images.

---

## 3. Semantic Difficulty Construction & Caveats

- **Exact DAG-safe Wu-Palmer similarity**: Because `meta.mat` is a DAG (nodes can have up to `3` parents), naive `2 * depth(LCA) / (depth(u) + depth(v))` can exceed `1.0` (observed `1.4444` during verification before fixing!). `WordNetTaxonomy.similarity()` uses the DAG-safe formula:
  $$\text{WuP}_{\text{DAG}}(u, v) = \frac{2 \cdot d(\text{LCA})}{2 \cdot d(\text{LCA}) + \text{dist}(u, \text{LCA}) + \text{dist}(v, \text{LCA})} \in [0, 1]$$
  which equals standard Wu-Palmer identically on trees and stays strictly bounded in `[0, 1]` on DAGs.
- **2-tier vs 3-tier definition**:
  - **2-tier** (default proposal): median split of `unknown_test` into `semantically_adjacent` (top 50% WuP to nearest known class) and `semantically_distant` (bottom 50%). Simple, high per-stratum class count (`100` each).
  - **3-tier** (optional alternative): tertiles (`semantically_adjacent`, `semantically_intermediate`, `semantically_distant`), increasing separation between the hardest and easiest bins at the cost of `~33%` fewer classes per bin (`67 / 67 / 66`).
- **Observed concentration caveat**: Because ImageNet-1K itself is heavily dense in fine-grained animal synsets (especially `118` dog breeds and many birds/insects), even random held-out "distant" classes frequently exhibit `WuP ≈ 0.82–0.84` against *some* known class! If sharper distant separation is desired (e.g., holding out an entire high-level subtree for `semantically_distant`), that is a separate design decision with a trade-off (loss of training coverage for that entire semantic domain).
- **Dog-breed XML exclusion interaction**: As recorded in `RD-005`, `21,439` dog-breed XML objects across `116` classes were excluded under strict WNID matching, lowering average candidate sources for dog-breed classes (`398.7` vs `540.4`). Branch-balanced allocation distributes dog breeds across `K`/`U_val`/`U_test` rather than concentrating them in a single split.
- **External pretraining caveat (SigLIP 2)**: `google/siglip2-base-patch16-224` may have encountered ImageNet-1K `unknown_test` classes during external web pretraining; class-split disjointness strictly isolates only scratch-trained models (`ResNet-50`, `ViT-B/16`, `Hiera`, `DINOv3`, `ConvNeXt V2`).

---

## 4. Historical review questions (methodology now approved)

1. **Class counts**: Approve `700 / 100 / 200`, or select an alternative (`800 / 0 / 200`, `600 / 100 / 300`, `500 / 100 / 400`, `800 / 50 / 150`, or custom counts).
2. **Proxy-unknown validation (`U_val`)**: Confirm whether `unknown_validation` is enabled (recommended for adaptive vs fixed optimizer pilot and hyperparameter checks without touching `unknown_test`).
3. **Difficulty tiers & rule**: Confirm `2`-tier vs `3`-tier DAG-safe Wu-Palmer quantile binning (or request subtree holdouts / visual-similarity adjunct diagnostics).
4. **Known eval split policy**: Confirm `split_official_val` (`50/50` source-grouped split of official `validation` into `known_validation` and `known_test`) vs reserving a slice of official `train` sources.
5. **Final manifest approval**: After selecting options 1–4, generate the exact candidate JSON via `scripts/prepare_class_partition.py generate`, inspect the WNIDs, record researcher sign-off (`"approved": true`, `"status": "APPROVED"`), and freeze its `class_lists_sha256` and file SHA-256 across all six architectures.

---

## 5. Exact Future Windows Commands

```powershell
$py = '..\test research\.venv\Scripts\python.exe'
$meta = 'D:/OSR-Datasets/devkit/data/meta.mat'
$dist = 'D:/OSR-Datasets/inventory/class_distribution.csv'
$study = 'D:/OSR-Study'

# 1. Inspect candidate split comparisons (read-only)
& $py -B scripts/prepare_class_partition.py recommend --meta-mat $meta --class-distribution $dist --difficulty-tiers 2

# 2. Generate one PROPOSED (unapproved) manifest after choosing counts/tiers
& $py -B scripts/prepare_class_partition.py generate --meta-mat $meta --class-distribution $dist `
    --name cand_700k_100uv_200u --known 700 --unknown-val 100 --unknown-test 200 `
    --strategy branch_balanced_random --difficulty-tiers 2 `
    --output "$study/class-split-proposed.json"

# 3. Validate proposal (fails closed under --require-approved until researcher approves)
& $py -B scripts/prepare_class_partition.py validate --manifest "$study/class-split-proposed.json" --meta-mat $meta
& $py -B scripts/prepare_class_partition.py validate --manifest "$study/class-split-approved.json" --meta-mat $meta --require-approved
```

## Final deterministic candidate

The researcher approved 700 known, 100 proxy-unknown validation, 200 unknown test, seed 42, branch-balanced random, and two DAG-safe Wu-Palmer tiers of 100 each. Known validation and test each receive half of the official validation sources. Known training uses official training sources only. [Exact JSON manifest](cand_700k_100uv_200u.json) and [human-readable roster and superclass counts](cand_700k_100uv_200u.md). Class-list SHA-256 `46fb70a6799d4464c83b7eccc44dca4cb485ed1eef4549aa67616978026fa4d6`; full JSON SHA-256 `5082caa0f0d5baa1c233fecf8bc08c9365db81114dce6ab5fdf8c04c8f213065`. The repeated generation was identical and canonical coverage, digest, labels and scores validated. The manifest remains `approved: false` until exact identity sign-off. No model performance was consulted.
