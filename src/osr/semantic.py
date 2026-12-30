"""Read-only SSB-inspired grouping from the approved WordNet partition."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.partition import validate_partition_manifest
from standard_vit.config import read_json
from standard_vit.repro import digest, json_digest


MANIFEST = Path(__file__).resolve().parents[2] / "docs/cand_700k_100uv_200u.json"
CLASS_LISTS_SHA256 = "46fb70a6799d4464c83b7eccc44dca4cb485ed1eef4549aa67616978026fa4d6"
MANIFEST_SHA256 = "35b9e7e615ee42f8c5213e411ece62cb87a2e8d4c278c721153baea7aff4a704"
STUDY_SHA256 = "fc6b0160d7b4a65c965ce3c53a6c67dbb234a217b095384023d0257e5a61f2e4"
TIERS = {"semantically_distant": "easy", "semantically_adjacent": "hard"}
GROUPS = ("overall", "easy", "hard")
GAP_KEYS = ("auroc", "auoscr", "unknown_rejection")
PROTOCOL = "ssb_inspired_wordnet_v1"


def approved_manifest(path=MANIFEST):
    spec = read_json(path)
    info = validate_partition_manifest(path, require_approved=True)
    if (info["class_lists_sha256"] != CLASS_LISTS_SHA256 or json_digest(spec) != MANIFEST_SHA256
            or spec["master_seed"] != 42):
        raise ValueError("Expected the approved seed-42 partition and frozen Wu–Palmer evidence")
    return spec


def study_binding(cohort):
    """Bind the verified study copy, whose JSON formatting differs from the Git copy."""
    if cohort.identity.get("class_split") not in {STUDY_SHA256, digest(MANIFEST)}:
        raise ValueError("Study class split is incompatible with the approved manifest")
    return approved_manifest()


def tier(value):
    # Short names are supported for historical fixtures only.
    if value in ("easy", "hard"):
        return value
    if not isinstance(value, str) or value not in TIERS:
        raise ValueError(f"Missing or invalid unknown difficulty: {value!r}")
    return TIERS[value]


def group_indices(rows, classes, *, manifest=None, view=None):
    """Join once by instance. Each group contains all known instances in the same order."""
    known, unknown = [], defaultdict(list)
    instances, sources, class_tiers = set(), {}, {}
    known_ids, unknown_ids = set(), set()
    for i, row in enumerate(rows):
        iid, source = row.get("instance_id"), row.get("source_image_id")
        if not iid or not source or iid in instances:
            raise ValueError("Missing source or missing/duplicate evaluation instance")
        instances.add(iid)
        if view is not None and row.get("condition") != view:
            raise ValueError("Evaluation row view differs from the approved feature view")
        label, wnid = row["label"], row.get("wnid")
        if type(label) is not int or not -1 <= label < classes:
            raise ValueError("Invalid evaluation label")
        if label >= 0:
            if row.get("partition") != "known_test" or row.get("difficulty"):
                raise ValueError("Invalid known test partition or difficulty")
            known.append(i)
            known_ids.add(wnid)
            group = "known"
        else:
            if row.get("partition") != "unknown_test":
                raise ValueError("Only held-out unknowns can enter semantic groups")
            raw = row.get("difficulty")
            group = tier(raw)
            if manifest is not None and manifest["unknown_difficulty"].get(wnid) != raw:
                raise ValueError(f"Unknown WNID or difficulty disagrees with approved manifest: {wnid}")
            if wnid and class_tiers.setdefault(wnid, group) != group:
                raise ValueError("Inconsistent difficulty for one unknown WNID")
            unknown_ids.add(wnid)
            unknown[group].append(i)
        if sources.setdefault(source, group) != group:
            raise ValueError("One source crosses test groups")
    if not known or not unknown or (known_ids & unknown_ids) - {None}:
        raise ValueError("Expected disjoint known and unknown test classes")
    if manifest is not None:
        if (classes != 700 or known_ids != set(manifest["known_test"])
                or unknown_ids != set(manifest["unknown_test"])):
            raise ValueError("Missing or unexpected approved test classes")
        for i in known:
            row = rows[i]
            if manifest["known_train"][row["label"]] != row["wnid"]:
                raise ValueError("Known class mapping disagrees with approved manifest")
    return {"overall": np.arange(len(rows)), **{
        name: np.asarray(known + indices) for name, indices in unknown.items()
    }}


def cohort_fingerprint(rows):
    fields = ("instance_id", "source_image_id", "source_split", "box_idx", "partition", "label", "wnid", "difficulty")
    return json_digest(sorted([row.get(key) for key in fields] for row in rows))


def class_diagnostics(rows, accepted, manifest):
    unknown = defaultdict(list)
    known_sources, unknown_sources = set(), set()
    known_labels = set()
    known_names = {}
    confused = Counter()
    for row, accept in zip(rows, accepted, strict=True):
        source = row["source_image_id"]
        if row["label"] >= 0:
            known_sources.add(source)
            known_labels.add(row["label"])
            known_names[row["label"]] = row.get("wnid")
        else:
            unknown_sources.add(source)
            unknown[row.get("wnid")].append((row, accept))
            if accept:
                confused[row["prediction"]] += 1

    def common(counter):
        return [{"class_index": label, "wnid": known_names.get(label), "count": count}
                for label, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:10]]

    result = {
        "known_classes": len(known_labels), "known_instances": len(rows) - sum(map(len, unknown.values())),
        "known_sources": len(known_sources), "unknown_classes": len(unknown) if None not in unknown else None,
        "unknown_instances": sum(map(len, unknown.values())), "unknown_sources": len(unknown_sources),
        "most_confused_known_classes": common(confused),
    }
    if None in unknown:
        return result
    per_class = {}
    for wnid, members in sorted(unknown.items()):
        errors = Counter(row["prediction"] for row, accept in members if accept)
        n = len(members)
        false_accepts = sum(errors.values())
        entry = {
            "difficulty": tier(members[0][0]["difficulty"]), "instances": n,
            "sources": len({row["source_image_id"] for row, _ in members}),
            "false_accepts": false_accepts, "false_acceptance": false_accepts / n,
            "rejection": (n - false_accepts) / n, "most_confused_known_classes": common(errors),
        }
        if manifest is not None:
            semantic = manifest["semantic_metrics"][wnid]
            entry.update(wu_palmer=semantic["wu_palmer"], nearest_known_wnid=semantic["nearest_known_wnid"])
        per_class[wnid] = entry
    result["per_unknown_class"] = per_class
    result["class_balanced_unknown_rejection"] = float(np.mean([c["rejection"] for c in per_class.values()]))
    if manifest is not None:
        proximity = rankdata([c["wu_palmer"] for c in per_class.values()])
        errors = rankdata([c["false_acceptance"] for c in per_class.values()])
        rho = float(np.corrcoef(proximity, errors)[0, 1]) if np.ptp(proximity) and np.ptp(errors) else None
        result["proximity_analysis"] = {
            "scope": "exploratory_taxonomic_class_level", "classes": len(per_class),
            "spearman_wu_palmer_vs_false_acceptance": rho,
            "undefined_reason": "constant ranks" if rho is None else None,
        }
    return result


def gaps(groups):
    return {name: groups["easy"][name] - groups["hard"][name] for name in GAP_KEYS}
