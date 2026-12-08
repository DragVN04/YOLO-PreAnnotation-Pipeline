"""Verify pilot cohort balance and characterize false negatives using raw BDD100K attributes."""

from collections import Counter
from pathlib import Path
from statistics import median

from scripts.prepare_gt import iter_bdd_records, normalize_box
from src.calibration_cohorts import image_digest
from src.evaluation_io import ROOT, Box
from src.evaluation_metrics import ERROR_TYPES, match_image
from src.taxonomy_mapper import TaxonomyMapper


def raw_reference(gt_meta: dict, gt: dict[str, list[Box]], sizes: dict, mapper: TaxonomyMapper) -> tuple[dict, dict]:
    """Reconstruct raw GT geometry and confirm alignment before using its object attributes."""
    attributes, scene = {}, {}
    for record in iter_bdd_records(ROOT / gt_meta["annotation_json"]):
        name = record["name"]
        if name not in gt:
            continue
        if name in scene:
            raise ValueError(f"Duplicate reference record for {name}")
        scene[name] = record["attributes"]
        width, height = sizes[name]
        rows = [(mapper.map_bdd(label["category"]).entry, label) for label in record["labels"]]
        in_scope = [(entry, label) for entry, label in rows if entry is not None]
        attributes[name] = []
        if len(in_scope) != len(gt[name]):
            raise ValueError(f"Raw GT and prepared GT box counts differ for {name}")
        for (entry, label), box in zip(in_scope, gt[name], strict=True):
            x, y, w, h = normalize_box(label["box2d"], width, height)
            coords = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            if entry.project_id != box.class_id or any(abs(a - b) > 1e-9 for a, b in zip(coords, box.xyxy, strict=True)):
                raise ValueError(f"Raw GT and prepared GT coordinates or class differ for {name}")
            attrs = label.get("attributes", {})
            area = w * width * h * height
            attributes[name].append({"area_px2": area, "occluded": attrs.get("occluded"),
                                     "truncated": attrs.get("truncated")})
    if attributes.keys() != gt.keys():
        raise ValueError(f"Missing raw GT for {sorted(gt.keys() - attributes.keys())}")
    return attributes, scene


def exact_duplicates(boxes: list[Box]) -> int:
    return len(boxes) - len({(box.class_id, box.xyxy) for box in boxes})


def audit_cohort(manifest: list[dict], metadata: dict, gt: dict, final: dict, attributes: dict, scene: dict,
                 calibration: dict, source: Path, arms: dict, mapper: TaxonomyMapper) -> dict:
    pairs, groups, hashes = {}, {}, {}
    area_cutoff = metadata["small_box_area_px2"]
    for row in manifest:
        name, arm = row["image"], row["arm"]
        pair = pairs.setdefault(row["pair_id"], {})
        if arm in pair or (len(gt[name]) != int(row["gt_boxes"])):
            raise ValueError(f"Invalid pairing or GT inventory for {name}")
        pair[arm] = row
        hashes[name] = image_digest(source / name)
        if hashes[name] != metadata["arms"][arm]["image_sha256"].get(name):
            raise ValueError(f"Pilot image SHA-256 differs for {name}")
        for manifest_key, raw_key in (("time_of_day", "timeofday"), ("scene", "scene"), ("weather", "weather")):
            if row[manifest_key] != scene[name][raw_key]:
                raise ValueError(f"Pilot metadata differs from raw BDD100K for {name}: {manifest_key}")

    pair_rows = []
    for pair_id, pair in pairs.items():
        if pair.keys() != arms.keys():
            raise ValueError(f"Pair {pair_id} does not contain both arms")
        a, b = (pair[key] for key in arms)
        pair_rows.append({"pair_id": pair_id, "manual": a["image"], "ai_assisted": b["image"],
                          "gt_box_gap": abs(int(a["gt_boxes"]) - int(b["gt_boxes"])),
                          "same_light": a["time_of_day"] == b["time_of_day"], "same_weather": a["weather"] == b["weather"],
                          "same_scene": a["scene"] == b["scene"]})
    for arm in arms:
        names = list(final[arm])
        counts = [len(gt[name]) for name in names]
        areas = [box["area_px2"] for name in names for box in attributes[name]]
        gt_counts = Counter(box.class_id for name in names for box in gt[name])
        final_counts = Counter(box.class_id for name in names for box in final[arm][name])
        groups[arm] = {"images": len(names), "gt_boxes": sum(counts), "final_boxes": sum(final_counts.values()),
                       "mean_boxes_per_image": sum(counts) / len(names), "median_boxes_per_image": median(counts),
                       "min_max_boxes_per_image": [min(counts), max(counts)], "median_area_px2": median(areas) if areas else None,
                       "small_gt_boxes": sum(area < area_cutoff for area in areas),
                       "gt_class_counts": {row.bdd_name: gt_counts[row.project_id] for row in mapper.classes},
                       "final_class_counts": {row.bdd_name: final_counts[row.project_id] for row in mapper.classes},
                       "images_with_zero_final_boxes": [name for name in names if not final[arm][name]],
                       "exact_duplicate_gt_boxes": sum(exact_duplicates(gt[name]) for name in names),
                       "exact_duplicate_final_boxes": sum(exact_duplicates(final[arm][name]) for name in names),
                       **{key: dict(Counter(scene[name][key] for name in names)) for key in ("timeofday", "weather", "scene")}}
    calibration_stems = {Path(name).stem.casefold() for name in calibration}
    calibration_hashes = set(calibration.values())
    return {"arms": groups, "pairs": pair_rows, "pilot_images_sha256": hashes,
            "image_digest_collision_count": len(hashes) - len(set(hashes.values())),
            "calibration_overlap": [name for name, digest in hashes.items()
                                    if Path(name).stem.casefold() in calibration_stems or digest in calibration_hashes],
            "raw_gt_geometry_verified": True, "cvat_image_inventory_and_dimensions_verified": True,
            "taxonomy": [row.bdd_name for row in mapper.classes], "small_box_area_px2": area_cutoff}


def recall_diagnostics(final: dict, gt: dict, attrs: dict, rows: list[dict], threshold: float, cutoff: float) -> dict:
    """Count FN by object properties and reuse the evaluator's disjoint error categories."""
    diagnostics = {}
    for arm, images in final.items():
        group = [row for row in rows if row["arm"] == arm]
        flagged = {key: {"gt": 0, "fn": 0} for key in ("small", "non_small", "occluded", "non_occluded",
                                                        "truncated", "non_truncated")}
        for name, boxes in images.items():
            missed = set(match_image(boxes, gt[name], threshold).false_negatives)
            for index, meta in enumerate(attrs[name]):
                names = ["small" if meta["area_px2"] < cutoff else "non_small"]
                names += [key if meta[key] else f"non_{key}" for key in ("occluded", "truncated")
                          if type(meta[key]) is bool]
                for key in names:
                    flagged[key]["gt"] += 1
                    flagged[key]["fn"] += index in missed
        for value in flagged.values():
            value["recall"] = 1 - value["fn"] / value["gt"] if value["gt"] else None
        diagnostics[arm] = {"attributes": flagged, "error_types": {key: sum(row[key] for row in group) for key in ERROR_TYPES},
                            "top_fn_images": sorted(group, key=lambda row: (-row["fn"], -row["fp"], row["image"]))[:5],
                            "top_fp_images": sorted(group, key=lambda row: (-row["fp"], -row["fn"], row["image"]))[:3]}
    return diagnostics
