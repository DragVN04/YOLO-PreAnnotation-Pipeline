"""Reproduce the V1 pilot comparison from CVAT, BDD100K and the original pre-label archive."""

import argparse
import logging
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import ijson
import yaml
from PIL import Image

from scripts.evaluate import iou_threshold, read_ground_truth, score_dataset
from scripts.prepare_pilot import OUTPUT_DIR, LOG_FIELDS, write_csv
from scripts.summarize_pilot import ARMS, pilot_exports, read_csv, read_cvat_boxes, timing_summary
from scripts.visualize_gt import render_comparison
from src.benchmark_audit import audit_cohort, raw_reference, recall_diagnostics
from src.benchmark_report import write_report, write_plots
from src.correction_analysis import EDIT_TYPES, compare_boxes, edit_rates
from src.cvat_archives import IMAGE_PREFIX, LABEL_PREFIX
from src.evaluation_io import (ROOT, Box, check_inventory, display_path, read_json_object, read_yolo_labels,
                               staged_output, write_json)
from src.evaluation_metrics import match_image
from src.taxonomy_mapper import DEFAULT_CONFIG, TaxonomyMapper


LOGGER = logging.getLogger(__name__)


def read_initial(path: Path, images: list[str], mapper: TaxonomyMapper) -> dict[str, list[Box]]:
    """Read the actual original CVAT import ZIP, with exact image and class inventory."""
    with ZipFile(path) as archive, TemporaryDirectory() as temp:
        config = yaml.safe_load(archive.read("data.yaml"))
        classes = {entry.project_id: entry.bdd_name for entry in mapper.classes}
        names = archive.read(config["val"]).decode("utf-8").splitlines()
        expected = {IMAGE_PREFIX + name for name in images}
        check_inventory(expected, set(names), path)
        if len(names) != len(expected) or config["names"] != classes:
            raise ValueError(f"{path}: duplicate frames or inconsistent taxonomy in the initial archive")
        result = {}
        for name in images:
            filename = Path(name).stem + ".txt"
            data = archive.read(LABEL_PREFIX + filename)
            working = Path(temp) / filename
            working.write_bytes(data)
            result[name] = list(read_yolo_labels(working, set(classes)).values())
    return result


def run(args: argparse.Namespace) -> Path:
    pilot = args.pilot_dir
    metadata = read_json_object(pilot / "qa" / "pilot_summary.json")
    manifest = read_csv(pilot / "qa" / "pilot_manifest.csv")
    labels = [row["image"] for row in manifest]
    if len(labels) != len(set(labels)) or {row["arm"] for row in manifest} != ARMS.keys():
        raise ValueError("Invalid pilot manifest image or arm assignments")
    mapper = TaxonomyMapper(args.taxonomy)
    gt_dir = ROOT / metadata["ground_truth"]
    ground_truth, gt_meta = read_ground_truth(gt_dir, mapper)
    gt = {name: ground_truth[name] for name in labels}
    sizes = {row["image"]: (row["width"], row["height"]) for row in gt_meta["images"] if row["image"] in gt}
    source = ROOT / metadata["source_images"]
    exports = pilot_exports(pilot, args.manual, args.assisted)
    log = args.log or pilot / "annotation_log.csv"
    timing = timing_summary(read_csv(log) if log.is_file() else [], manifest)
    final, quality, by_class, by_image = {}, [], [], []
    for arm, path in exports.items():
        names = [row["image"] for row in manifest if row["arm"] == arm]
        final[arm] = read_cvat_boxes(path, {name: sizes[name] for name in names}, mapper)
        overall, classes, images, _ = score_dataset(final[arm], {name: gt[name] for name in names}, mapper,
                                                     args.iou_threshold, False, compute_ap=False)
        quality.append({"arm": arm, "images": len(names), **overall["micro"]})
        by_image.extend({"arm": arm, **row} for row in images)
        by_class.extend({"arm": arm, **{key: value for key, value in row.items() if key != "ap50"}} for row in classes)

    LOGGER.info("Checking raw GT attributes and image identities for %d pilot frames", len(gt))
    attrs, conditions = raw_reference(gt_meta, gt, sizes, mapper)
    calibration = read_json_object(ROOT / metadata["calibration_metadata"])["calibration_images_sha256"]
    audit = audit_cohort(manifest, metadata, gt, final, attrs, conditions, calibration, source, ARMS, mapper)
    diagnostics = recall_diagnostics(final, gt, attrs, by_image, args.iou_threshold, audit["small_box_area_px2"])

    initial_path = args.initial or pilot / "ai_assisted_yolo.zip"
    correction = {"method": "snapshot_one_to_one", "initial_archive": display_path(initial_path),
                  "match_iou": args.edit_iou, "unchanged_edge_tolerance_px": 1.0, "available": initial_path.is_file()}
    correction_rows, before_after = [], None
    if initial_path.is_file():
        assisted = final["ai_assisted"]
        initial = read_initial(initial_path, list(assisted), mapper)
        totals, events = Counter(), {}
        for name in assisted:
            counts, events[name] = compare_boxes(initial[name], assisted[name], sizes[name], args.edit_iou)
            totals.update(counts)
            correction_rows.append({"image": name, **counts, **edit_rates(counts)})
        correction.update(totals=dict(totals), **edit_rates(totals), events=events)
        gt_subset = {name: gt[name] for name in assisted}
        before, _, _, _ = score_dataset(initial, gt_subset, mapper, args.iou_threshold, False, compute_ap=False)
        before_after = {"initial": before["micro"], "final": {key: quality[1][key] for key in before["micro"]}}

    inference_file = ROOT / metadata["prediction_run"] / "inference_summary.json"
    inference = read_json_object(inference_file) if inference_file.is_file() else {}
    delta = {key: quality[1][key] - quality[0][key] if None not in (quality[0][key], quality[1][key]) else None
             for key in ("precision", "recall", "f1", "mean_tp_iou")}
    summary = {"status": "pilot_only", "evaluation_iou": args.iou_threshold,
               "ground_truth": display_path(gt_dir), "taxonomy": display_path(args.taxonomy), "confidence": metadata["confidence"],
               "seed": metadata["seed"], "pilot_images": labels, "exports": {arm: display_path(path) for arm, path in exports.items()},
               "annotation_log": display_path(log), "quality": quality, "ai_minus_manual": delta, "time": timing,
               "inference_reference": {"seconds": inference.get("wall_time_seconds"), "images": inference.get("images_processed"),
                                       "file": display_path(inference_file)}, "before_after": before_after}
    with staged_output(args.output_dir, pilot, gt_dir, source) as stage:
        write_json(stage / "benchmark_summary.json", summary)
        write_json(stage / "dataset_comparability.json", audit)
        write_json(stage / "recall_error_analysis.json", diagnostics)
        write_csv(stage / "per_class_comparison.csv", tuple(by_class[0]), by_class)
        write_csv(stage / "per_image_comparison.csv", tuple(by_image[0]), by_image)
        write_csv(stage / "time_analysis.csv", (*LOG_FIELDS[:4], *LOG_FIELDS[5:7], "total_seconds"), timing["rows"])
        write_json(stage / "correction_summary.json", correction)
        write_csv(stage / "correction_analysis.csv", ("image", "initial_boxes", "final_boxes", *EDIT_TYPES,
                  "acceptance_rate_pct", "correction_rate_pct", "addition_rate_pct"), correction_rows)
        visual = stage / "visualizations"
        visual.mkdir()
        names = {row.project_id: row.bdd_name for row in mapper.classes}
        for arm, cases in diagnostics.items():
            selected = dict.fromkeys(row["image"] for row in [*cases["top_fn_images"][:3], *cases["top_fp_images"][:1]])
            for name in selected:
                with Image.open(source / name) as image:
                    rendered = render_comparison(image.convert("RGB"), name, gt[name], final[arm][name],
                                                 match_image(final[arm][name], gt[name], args.iou_threshold), names,
                                                 args.iou_threshold, "errors", include_original=True,
                                                 right_title=f"{ARMS[arm]} final")
                rendered.save(visual / f"{arm}_{name}", format="JPEG", quality=92, subsampling=0)
        write_plots(stage / "plots", summary, by_class, correction)
        write_report(stage, summary, audit, diagnostics, correction)
    return args.output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "benchmark")
    parser.add_argument("--manual", type=Path)
    parser.add_argument("--assisted", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--iou-threshold", type=iou_threshold, default=0.5)
    parser.add_argument("--edit-iou", type=iou_threshold, default=0.5)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        LOGGER.info("Saved benchmark to %s", run(parser.parse_args()))
    except (OSError, KeyError, ValueError, ET.ParseError, BadZipFile, ijson.JSONError, yaml.YAMLError) as error:
        LOGGER.error("Benchmark failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
