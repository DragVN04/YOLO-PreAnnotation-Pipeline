"""Evaluate saved YOLO pre-labels against a prepared BDD100K cohort."""

import argparse
import logging
from collections import Counter
from pathlib import Path
from statistics import fmean

from src.evaluation_io import (
    GROUND_TRUTH_DIR, PREDICTIONS_DIR, ROOT, Box, check_inventory, display_path, image_label_names,
    label_inventory, read_inference_summary, read_json_object, read_predictions, read_yolo_labels,
    staged_output, taxonomy_rows,
)
from src.evaluation_metrics import AP_IOU, ERROR_TYPES, Tally, analyze_errors, average_precision_50, match_image
from src.evaluation_report import write_reports
from src.taxonomy_mapper import DEFAULT_CONFIG, TaxonomyMapper


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = ROOT / "outputs" / "evaluation"


def read_ground_truth(directory: Path, mapper: TaxonomyMapper) -> tuple[dict[str, list[Box]], dict]:
    """Load every image listed in the GT manifest, including explicit empty labels."""
    path = directory / "gt_summary.json"
    summary = read_json_object(path)
    if summary.get("taxonomy_version") != mapper.metadata["taxonomy_version"] or summary.get("taxonomy") != taxonomy_rows(mapper):
        raise ValueError(f"{path}: Ground Truth taxonomy differs from the configured taxonomy")
    images = summary.get("images")
    if not isinstance(images, list) or not images or any(
        not isinstance(row, dict) or not isinstance(row.get("image"), str)
        or type(row.get("boxes")) is not int or row["boxes"] < 0 for row in images
    ):
        raise ValueError(f"{path}: invalid Ground Truth image manifest")
    labels = image_label_names([row["image"] for row in images])
    if len(labels) != summary.get("total_images"):
        raise ValueError(f"{path}: manifest image count differs from total_images")
    label_dir = directory / "labels"
    check_inventory(set(labels.values()), label_inventory(label_dir), label_dir)
    class_ids = {entry.project_id for entry in mapper.classes}
    ground_truth = {}
    for row in images:
        name = row["image"]
        label = label_dir / labels[name]
        boxes = list(read_yolo_labels(label, class_ids).values())
        if len(boxes) != row["boxes"]:
            raise ValueError(f"{label}: box count differs from the Ground Truth manifest")
        ground_truth[name] = boxes
    return ground_truth, summary


def score_dataset(predictions: dict[str, list[Box]], ground_truth: dict[str, list[Box]],
                  mapper: TaxonomyMapper, threshold: float, has_confidence: bool, *,
                  compute_ap: bool = True) -> tuple[dict, list, list, dict]:
    """Aggregate fixed-threshold metrics, independently ranked AP50, and error evidence."""
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be greater than zero and at most one")
    if predictions.keys() != ground_truth.keys():
        raise ValueError("Prediction and Ground Truth image inventories differ")
    tallies = {entry.project_id: Tally() for entry in mapper.classes}
    ap_ranked = {entry.project_id: [] for entry in mapper.classes}
    image_metrics, error_images = [], []
    error_counts = Counter(dict.fromkeys(ERROR_TYPES, 0))

    # The same image and label order breaks score ties everywhere, including AP.
    for name in sorted(ground_truth, key=lambda image: (image.casefold(), image)):
        gt, pred = ground_truth[name], predictions[name]
        matches = match_image(pred, gt, threshold)
        for box in gt:
            tallies[box.class_id].ground_truth_boxes += 1
        for box in pred:
            tallies[box.class_id].predicted_boxes += 1
        for match in matches.true_positives:
            tallies[pred[match.prediction].class_id].add_tp(match.iou)

        if compute_ap and has_confidence:
            ap_matches = matches if threshold == AP_IOU else match_image(pred, gt, AP_IOU)
            matched_indices = {match.prediction for match in ap_matches.true_positives}
            for index, box in enumerate(pred):
                if box.confidence is None:
                    raise ValueError(f"{name}: cannot calculate AP50 with missing confidence")
                ap_ranked[box.class_id].append((box.confidence, index in matched_indices))

        errors = analyze_errors(pred, gt, matches, threshold)
        counts = Counter(error["type"] for error in errors)
        error_counts.update(counts)
        tally = Tally(len(gt), len(pred), len(matches.true_positives), sum(m.iou for m in matches.true_positives))
        row = {"image": name, **tally.metrics(), "error_count": len(errors),
               **{kind: counts[kind] for kind in ERROR_TYPES}}
        image_metrics.append(row)
        if errors:
            error_images.append({**row, "errors": errors})

    per_class = []
    for entry in mapper.classes:
        class_id = entry.project_id
        tally = tallies[class_id]
        ap = average_precision_50(ap_ranked[class_id], tally.ground_truth_boxes) if compute_ap and has_confidence else None
        per_class.append({"project_id": class_id, "class_name": entry.bdd_name, **tally.metrics(), "ap50": ap})

    supported = [row for row in per_class if row["ground_truth_boxes"]]
    aps = [row["ap50"] for row in supported if row["ap50"] is not None]
    overall = {
        "total_images": len(image_metrics),
        "images_without_ground_truth_boxes": sum(row["ground_truth_boxes"] == 0 for row in image_metrics),
        "images_without_predictions": sum(row["predicted_boxes"] == 0 for row in image_metrics),
        "micro": Tally.combine(list(tallies.values())).metrics(),
        "macro": {key: fmean(row[key] for row in supported) if supported else None
                  for key in ("precision", "recall", "f1")},
        "classes_with_ground_truth": len(supported),
        "map50": fmean(aps) if aps else None,
    }
    # Joint classification/localization incidents count once in the review queue.
    error_images.sort(key=lambda row: (-row["error_count"], -row["fn"], row["image"]))
    diagnostics = {"counts": dict(error_counts), "total_errors": sum(error_counts.values()), "images": error_images}
    return overall, per_class, image_metrics, diagnostics


def evaluate(pred_dir: Path, gt_dir: Path, output_dir: Path, mapper: TaxonomyMapper,
             threshold: float = 0.5) -> dict:
    """Read the exact cohort, evaluate predictions and publish the five reports."""
    inference = read_inference_summary(pred_dir, mapper)
    ground_truth, gt_summary = read_ground_truth(gt_dir, mapper)
    predictions, has_confidence = read_predictions(pred_dir, list(ground_truth), mapper, inference)
    LOGGER.info("Scoring %d images at IoU >= %g", len(ground_truth), threshold)
    overall, per_class, per_image, diagnostics = score_dataset(predictions, ground_truth, mapper, threshold, has_confidence)
    for key in ("source", "weights"):
        if isinstance(inference.get(key), str):
            inference[key] = display_path(Path(inference[key]))
    metrics = {
        "configuration": {
            "prediction_run": display_path(pred_dir), "ground_truth_dir": display_path(gt_dir),
            "annotation_json": gt_summary["annotation_json"], "source_images": gt_summary["source_images"],
            "inference": inference, "iou_threshold": threshold, "ap_iou_threshold": AP_IOU,
            "confidence_source": display_path(pred_dir / "predictions.csv") if has_confidence else None,
            "ap50_unavailable_reason": (
                "predictions.csv is missing" if not has_confidence else
                "no classes have Ground Truth" if overall["classes_with_ground_truth"] == 0 else None
            ),
            "bdd_classes_out_of_scope": list(mapper.bdd_out_of_scope),
            "excluded_annotations_by_category": gt_summary["excluded_annotations_by_category"],
        },
        **overall,
    }
    with staged_output(output_dir, pred_dir, gt_dir) as stage:
        write_reports(stage, metrics, per_class, per_image, diagnostics)
    LOGGER.info("Wrote results for %d images to %s", metrics["total_images"], output_dir)
    return metrics


def iou_threshold(value: str) -> float:
    threshold = float(value)
    if not 0 < threshold <= 1:
        raise argparse.ArgumentTypeError("IoU threshold must be greater than zero and at most one")
    return threshold


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--gt-dir", type=Path, default=GROUND_TRUTH_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--iou-threshold", type=iou_threshold, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        evaluate(args.pred_dir, args.gt_dir, args.output_dir, TaxonomyMapper(args.taxonomy), args.iou_threshold)
    except (OSError, ValueError, KeyError) as error:
        LOGGER.error("Evaluation failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
