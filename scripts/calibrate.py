"""Tune YOLO confidence thresholds and validate a frozen policy on unseen images."""

import argparse
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from scripts.evaluate import read_ground_truth
from src.calibration import (CostWeights, choices, class_choices, compare_predictions, cost_reduction,
                             evaluate_boxes, filter_predictions)
from src.calibration_cohorts import image_digest, make_cohorts, require_disjoint, require_distinct_content
from src.calibration_report import write_calibration_report, write_validation_report
from src.confidence import ConfidencePolicy, load_policy, probability
from src.evaluation_io import (GROUND_TRUTH_DIR, PREDICTIONS_DIR, ROOT, Box, display_path, read_inference_summary,
                               read_json_object, read_predictions, staged_output, write_json)
from src.taxonomy_mapper import TaxonomyMapper


LOGGER = logging.getLogger(__name__)
OUTPUTS = ROOT / "outputs"
INPUTS = OUTPUTS / "calibration_inputs"
BASELINE_DIR = OUTPUTS / "evaluation"
DEFAULT_SETTINGS = ROOT / "configs" / "calibration.yaml"


@dataclass
class PredictionRun:
    boxes: dict[str, list[Box]]
    summary: dict

    @property
    def floor(self) -> float:
        return probability(self.summary.get("confidence_threshold"))

    @classmethod
    def load(cls, path: Path, names: list[str], mapper: TaxonomyMapper) -> "PredictionRun":
        summary = read_inference_summary(path, mapper)
        boxes, has_confidence = read_predictions(path, names, mapper, summary)
        if not has_confidence or summary.get("confidence_profile"):
            raise ValueError(f"{path}: calibration needs confidence and unfiltered per-class output")
        return cls(boxes, summary)


def verify_filtering(run: PredictionRun) -> dict:
    """Require the observed settings under which score-prefix filtering is valid."""
    post = run.summary.get("postprocess", {})
    cap = post.get("max_det")
    if (run.summary.get("confidence_export") != "unrounded" or post.get("fp16") is not False
        or post.get("agnostic_nms") is not False or post.get("head_agnostic_nms") is not False
        or type(cap) is not int or cap < 1):
        raise ValueError("Offline filtering requires unrounded FP32 export and class-aware postprocessing")
    max_boxes = max(map(len, run.boxes.values()), default=0)
    head_cap = post.get("head_max_det")
    if max_boxes >= cap or (post.get("end2end") and (type(head_cap) is not int or head_cap > cap)):
        raise ValueError("max_det may truncate offline candidates. Supply direct inference runs per threshold.")
    floor = ConfidencePolicy(run.floor)
    for image, boxes in run.boxes.items():
        scores = [box.confidence for box in boxes]
        if (any(not floor.accepts(box.class_id, box.confidence) for box in boxes)
            or scores != sorted(scores, reverse=True)):
            raise ValueError(f"{image}: unexpected confidence filtering or result order")
    return {"end2end": post["end2end"], "max_det": cap, "largest_low_conf_export": max_boxes,
            "class_agnostic_nms": post["agnostic_nms"], "confidence_comparison": "strict > in FP32"}


def verify_run_settings(original: PredictionRun, candidate: PredictionRun) -> None:
    for key in ("weights", "imgsz", "batch", "device", "weights_sha256", "postprocess",
                "ultralytics_version", "torch_version"):
        if key in original.summary and original.summary[key] != candidate.summary.get(key):
            raise ValueError(f"Inference runs differ in {key}")


def archive_predictions(path: Path, run: PredictionRun, gt_summary: dict, mapper: TaxonomyMapper) -> None:
    names = {row.project_id: row.bdd_name for row in mapper.classes}
    write_json(path, {"inference": run.summary, "bbox_format": "normalized_xyxy", "images": [
        {"image": row["image"], "width": row["width"], "height": row["height"], "predictions": [
            {"project_id": box.class_id, "class_name": names[box.class_id], "confidence": box.confidence,
             "bbox": box.xyxy} for box in run.boxes[row["image"]]
        ]} for row in gt_summary["images"]
    ]})


def compare_configurations(policies: dict, predictions: dict, ground_truth: dict, mapper: TaxonomyMapper,
                           iou: float, weights: CostWeights) -> tuple[list[dict], list[dict]]:
    overall, classes = [], []
    for name, boxes in predictions.items():
        metrics, class_metrics = evaluate_boxes(boxes, ground_truth, mapper, iou, weights)
        overall.append({"configuration": name, "global_threshold": policies[name].global_threshold, **metrics})
        classes += [{"configuration": name, "threshold": policies[name].threshold(row["project_id"]), **row}
                    for row in class_metrics]
    baseline_cost = overall[0]["correction_cost"]
    for row in overall:
        row["cost_reduction_pct"] = cost_reduction(baseline_cost, row["correction_cost"])
    return overall, classes


def run_sweep(args: argparse.Namespace, mapper: TaxonomyMapper) -> None:
    gt, gt_meta = read_ground_truth(args.gt_dir, mapper)
    baseline = read_json_object(args.baseline_dir / "baseline_metrics.json")
    errors = read_json_object(args.baseline_dir / "error_analysis.json")["counts"]
    direct = PredictionRun.load(args.baseline_pred_dir, list(gt), mapper)
    low = PredictionRun.load(args.pred_dir, list(gt), mapper)
    verify_run_settings(direct, low)
    iou = baseline["configuration"]["iou_threshold"]
    if baseline["configuration"]["inference"]["confidence_threshold"] != direct.floor:
        raise ValueError("Baseline inference threshold differs from the baseline Evaluation report")

    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    thresholds = sorted({probability(value) for value in (args.thresholds or settings["thresholds"])} | {direct.floor})
    if thresholds[0] < low.floor:
        raise ValueError(f"Requested threshold below saved confidence floor {low.floor:g}")
    cost_settings = settings["cost_weights"]
    weights = CostWeights(args.cost_add if args.cost_add is not None else cost_settings["add"],
                          args.cost_delete if args.cost_delete is not None else cost_settings["delete"])
    minimum = args.min_class_gt if args.min_class_gt is not None else settings["minimum_class_ground_truth"]
    if type(minimum) is not int or minimum < 1:
        raise ValueError("minimum_class_ground_truth must be a positive integer")

    settings_check = None
    parity = compare_predictions(filter_predictions(low.boxes, ConfidencePolicy(direct.floor)), direct.boxes)
    if args.direct_runs_dir is None:
        settings_check = verify_filtering(low)
        if not parity["consistent"]:
            raise ValueError("Offline predictions differ from archived baseline. Supply --direct-runs-dir.")
        point_predictions = {threshold: filter_predictions(low.boxes, ConfidencePolicy(threshold))
                             for threshold in thresholds}
    else:
        point_predictions = {}
        for threshold in thresholds:
            run = PredictionRun.load(args.direct_runs_dir / f"conf_{threshold:g}", list(gt), mapper)
            verify_run_settings(low, run)
            if run.floor != threshold:
                raise ValueError(f"Direct run has the wrong confidence for {threshold:g}")
            point_predictions[threshold] = run.boxes
        if low.summary.get("postprocess", {}).get("agnostic_nms") is not False or any(
            max(map(len, rows.values())) >= low.summary["postprocess"]["max_det"]
            for rows in point_predictions.values()
        ):
            raise ValueError("Direct-run composition requires class-aware NMS and no image at max_det")

    global_rows, class_rows = [], []
    for threshold, predictions in point_predictions.items():
        overall, per_class = evaluate_boxes(predictions, gt, mapper, iou, weights)
        global_rows.append({"threshold": threshold, **overall})
        class_rows += [{"threshold": threshold, **row} for row in per_class]
        LOGGER.info("conf %.2f | TP %d FP %d FN %d | correction cost %.2f", threshold,
                    overall["tp"], overall["fp"], overall["fn"], overall["correction_cost"])

    winners = choices(global_rows)
    global_policy = ConfidencePolicy(winners["best_cost"]["threshold"])
    class_policy, class_detail = class_choices(class_rows, mapper, global_policy.global_threshold, minimum)
    policies = {"baseline": ConfidencePolicy(direct.floor), "global": global_policy, "per_class": class_policy}
    if args.direct_runs_dir is None:
        class_predictions = filter_predictions(low.boxes, class_policy)
    else:
        class_predictions = {name: [box for row in mapper.classes
                                   for box in point_predictions[class_policy.threshold(row.project_id)][name]
                                   if box.class_id == row.project_id] for name in gt}
    comparison, by_class = compare_configurations(policies, {
        "baseline": direct.boxes, "global": point_predictions[global_policy.global_threshold],
        "per_class": class_predictions,
    }, gt, mapper, iou, weights)
    if baseline["total_images"] != len(gt) or any(comparison[0][key] != baseline["micro"][key]
                                                  for key in ("ground_truth_boxes", "tp", "fp", "fn")):
        raise ValueError("Baseline metrics cannot be reproduced using the provided GT and baseline predictions")
    source = ROOT / gt_meta["source_images"]
    metadata = {
        "calibration_images_sha256": {name: image_digest(source / name) for name in gt},
        "ground_truth_dir": display_path(args.gt_dir), "low_confidence_dir": display_path(args.pred_dir),
        "baseline_evaluation_dir": display_path(args.baseline_dir), "baseline_inference": baseline["configuration"]["inference"],
        "baseline_error_counts": errors, "iou_threshold": iou, "thresholds": thresholds, "minimum_class_ground_truth": minimum,
        "cost_weights": asdict(weights), "inference": low.summary, "offline_parity_at_baseline": parity,
        "offline_settings_check": settings_check, "threshold_source": "offline" if settings_check else "direct_runs",
        "direct_runs_dir": display_path(args.direct_runs_dir) if args.direct_runs_dir else None,
    }
    with staged_output(args.output_dir, args.gt_dir, args.pred_dir, args.baseline_dir, args.baseline_pred_dir) as stage:
        archive_predictions(stage / "predictions_low_conf.json", low, gt_meta, mapper)
        write_json(stage / "run_config.json", metadata)
        write_calibration_report(stage, metadata, winners, class_detail, global_rows, class_rows, comparison, by_class,
                                 global_policy.config(mapper), class_policy.config(mapper))
    LOGGER.info("Saved calibration reports to %s", args.output_dir)


def run_validation(args: argparse.Namespace, mapper: TaxonomyMapper) -> None:
    metadata = read_json_object(args.calibration_dir / "run_config.json")
    gt, gt_meta = read_ground_truth(args.gt_dir, mapper)
    calibration = metadata["calibration_images_sha256"]
    require_disjoint(list(calibration), list(gt))
    source = ROOT / gt_meta["source_images"]
    validation = {name: image_digest(source / name) for name in gt}
    require_distinct_content(calibration, validation)
    cohort = read_json_object(args.cohorts) if args.cohorts else None
    if cohort and (cohort["calibration_sha256"] != calibration or cohort["validation_sha256"] != validation):
        raise ValueError("Validation data differs from the preselected cohort manifest")

    run = PredictionRun.load(args.pred_dir, list(gt), mapper)
    verify_run_settings(PredictionRun({}, metadata["inference"]), run)
    verify_filtering(run)
    policies = {"baseline": ConfidencePolicy(metadata["baseline_inference"]["confidence_threshold"]),
                "global": load_policy(args.calibration_dir / "global_inference.yaml", mapper),
                "per_class": load_policy(args.calibration_dir / "calibrated_inference.yaml", mapper)}
    if any(policy.minimum([row.project_id for row in mapper.classes]) < run.floor for policy in policies.values()):
        raise ValueError("Independent prediction floor is higher than a frozen threshold")
    weights = CostWeights(**metadata["cost_weights"])
    comparison, classes = compare_configurations(policies, {name: filter_predictions(run.boxes, policy)
                                                           for name, policy in policies.items()},
                                                  gt, mapper, metadata["iou_threshold"], weights)
    with staged_output(args.output_dir, args.calibration_dir, args.pred_dir, args.gt_dir) as stage:
        write_json(stage / "validation_config.json", {
            "calibration_run": display_path(args.calibration_dir), "validation_images_sha256": validation,
            "gt_dir": display_path(args.gt_dir), "pred_dir": display_path(args.pred_dir),
            "cohort_manifest": display_path(args.cohorts) if args.cohorts else None,
            "validation_seed": cohort["validation_seed"] if cohort else None,
            "cost_weights": metadata["cost_weights"], "iou_threshold": metadata["iou_threshold"],
            "inference": run.summary, "policies": {name: policy.config(mapper) for name, policy in policies.items()},
        })
        write_validation_report(stage, comparison, classes)
    LOGGER.info("Saved independent validation for %d disjoint images to %s", len(gt), args.output_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cohorts = commands.add_parser("cohorts", help="Select a fixed independent sample and export both image lists.")
    cohorts.add_argument("--gt-dir", type=Path, default=GROUND_TRUTH_DIR)
    cohorts.add_argument("--output-dir", type=Path, default=INPUTS / "cohorts")
    cohorts.add_argument("--validation-count", type=int, default=100)
    cohorts.add_argument("--seed", type=int, default=42)

    sweep = commands.add_parser("sweep", help="Select confidence thresholds on the calibration cohort.")
    sweep.add_argument("--pred-dir", type=Path, default=INPUTS / "calibration_005")
    sweep.add_argument("--gt-dir", type=Path, default=GROUND_TRUTH_DIR)
    sweep.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    sweep.add_argument("--baseline-pred-dir", type=Path, default=PREDICTIONS_DIR)
    sweep.add_argument("--output-dir", type=Path, default=OUTPUTS / "calibration")
    sweep.add_argument("--config", type=Path, default=DEFAULT_SETTINGS)
    sweep.add_argument("--thresholds", type=float, nargs="+")
    sweep.add_argument("--cost-add", type=float)
    sweep.add_argument("--cost-delete", type=float)
    sweep.add_argument("--min-class-gt", type=int)
    sweep.add_argument("--direct-runs-dir", type=Path, help="Directory with direct inference runs named conf_<threshold>.")

    validation = commands.add_parser("validate", help="Score frozen policies on a disjoint cohort without tuning.")
    validation.add_argument("--calibration-dir", type=Path, default=OUTPUTS / "calibration")
    validation.add_argument("--pred-dir", type=Path, default=INPUTS / "validation_005")
    validation.add_argument("--gt-dir", type=Path, default=INPUTS / "validation_gt")
    validation.add_argument("--cohorts", type=Path, help="Optionally require the preselected SHA-256 cohort manifest.")
    validation.add_argument("--output-dir", type=Path, default=OUTPUTS / "calibration_validation")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        mapper = TaxonomyMapper()
        if args.command == "cohorts":
            _, summary = read_ground_truth(args.gt_dir, mapper)
            make_cohorts(summary, ROOT / summary["source_images"], args.output_dir, args.validation_count, args.seed)
        elif args.command == "sweep":
            run_sweep(args, mapper)
        else:
            run_validation(args, mapper)
    except (KeyError, OSError, ValueError, TypeError, yaml.YAMLError) as error:
        LOGGER.error("Calibration failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
