"""Read existing pipeline reports through a fixed catalog of public artifacts."""

import csv
from datetime import datetime, timedelta, timezone
import json
from math import isfinite
from pathlib import PurePosixPath
import re

from scripts.evaluate import read_ground_truth, score_dataset
from src.dashboard_runs import inside
from src.evaluation_io import read_inference_summary, read_predictions, taxonomy_rows


QUALITY = ("ground_truth_boxes", "predicted_boxes", "tp", "fp", "fn", "precision", "recall", "f1", "mean_tp_iou")
COST = (*QUALITY, "correction_cost", "cost_reduction_pct")
TIMES = ("annotation_seconds", "review_seconds", "total_seconds", "seconds_per_image")
RATES = ("correction_rate_pct", "acceptance_rate_pct", "addition_rate_pct")
CATALOG = {
    "evaluation": ("evaluation", "baseline_metrics.json", {
        "report": "evaluation_report.md", "classes": "per_class_metrics.csv", "images": "per_image_metrics.csv",
    }),
    "qa": ("gt_visualization", "review_summary.json", {"index": "review_index.csv"}),
    "calibration": ("calibration", "run_config.json", {
        "report": "calibration_report.md", "sweep": "sweep_results.csv", "classes": "per_class_sweep.csv",
        "profile": "calibrated_inference.yaml", "global-profile": "global_inference.yaml",
        "plot-quality": "plots/precision_recall_f1_vs_conf.png", "plot-cost": "plots/correction_cost_vs_conf.png",
        "plot-error": "plots/fp_fn_vs_conf.png", "plot-class": "plots/per_class_f1_vs_conf.png",
    }),
    "validation": ("calibration_validation", "validation_metrics.json", {
        "report": "validation_report.md", "comparison": "baseline_vs_calibrated.csv",
        "classes": "baseline_vs_calibrated_per_class.csv",
    }),
    "benchmark": ("benchmark", "benchmark_summary.json", {
        "report": "benchmark_report.md", "comparison": "benchmark_comparison.csv",
        "classes": "per_class_comparison.csv", "images": "per_image_comparison.csv",
        "correction": "correction_analysis.csv", "plot-quality": "plots/quality.png",
        "plot-correction": "plots/correction_breakdown.png", "plot-before-after": "plots/before_after.png",
        "plot-timing": "plots/total_seconds.png", "cvat-working-time": "cvat_working_time_events.csv",
    }),
}
REPORT_SUFFIX = r"(?:_[0-9]{8}-[0-9]{6})?"
ARM_IDS = {"manual", "ai_assisted"}
REPORT_TIME_ZONE = timezone(timedelta(hours=7))
REPORT_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, csv.Error)


def safe_path(path):
    """Only display project-relative provenance, even for artifacts copied from another machine."""
    if isinstance(path, str) and re.fullmatch(r"(?:outputs|configs|data/raw)(?:/[\w.-]+)+", path):
        if not {".", ".."}.intersection(path.split("/")):
            return path
    return None


def json_object(directory, name, *, optional=False):
    path = inside(directory, name)
    if optional and not path.is_file():
        return {}
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def number(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("Expected a numeric metric")
    result = float(value)
    if not isfinite(result):
        raise ValueError("Expected a finite metric")
    return int(result) if result.is_integer() else result


def metrics(row, fields):
    return {key: number(row.get(key)) for key in fields}


def report_date(data, timestamp, artifact):
    for key in ("generated_at", "created_at"):
        value = data.get(key)
        if isinstance(value, str):
            try:
                date = datetime.fromisoformat(value)
                return date.replace(tzinfo=date.tzinfo or REPORT_TIME_ZONE).astimezone(REPORT_TIME_ZONE), "metadata"
            except ValueError:
                pass
    if timestamp:
        try:
            return datetime.strptime(timestamp, "%Y%m%d-%H%M%S").replace(tzinfo=REPORT_TIME_ZONE), "folder"
        except ValueError:
            pass
    return datetime.fromtimestamp(artifact.stat().st_mtime, REPORT_TIME_ZONE), "file"


def model_name(inference):
    weights = inference.get("weights")
    if isinstance(weights, str):
        model = PurePosixPath(weights.replace("\\", "/")).stem
        if re.fullmatch(r"[\w.-]{1,100}", model):
            return re.sub(r"^yolo", "YOLO", model, flags=re.IGNORECASE)
    return None


def csv_rows(path, text_fields, numeric_fields, *, optional=False, timing_fields=()):
    if optional and not path.is_file():
        return None
    fields = {*text_fields, *numeric_fields}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if not reader.fieldnames or not fields.issubset(reader.fieldnames) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicate report CSV columns")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed report CSV row")
            try:
                timing = metrics(row, timing_fields)
            except ValueError:
                timing = dict.fromkeys(timing_fields)
            rows.append({**{key: row[key] for key in text_fields}, **metrics(row, numeric_fields), **timing})
        return rows


def taxonomy(root, mapper):
    result = {**mapper.metadata, "classes": taxonomy_rows(mapper), "out_of_scope": mapper.bdd_out_of_scope,
              "splits": {}, "source": "configs/taxonomy.yaml"}
    reports = inside(root, "reports", "taxonomy")
    if not inside(reports, "mapping_report.json").is_file():
        return result
    data = json_object(reports, "mapping_report.json")
    for split, row in data["splits"].items():
        result["splits"][split] = {
            **metrics(row, ("records", "records_with_local_image", "bbox_total")),
            "label_file": safe_path(row.get("label_file")),
            "classes": [{"bdd_name": item["bdd_name"], "status": item["status"],
                         "bbox_count": number(item["bbox_count"])} for item in row["classes"]],
        }
    result["statistics_source"] = "reports/taxonomy/mapping_report.json"
    return result


class Reports:
    def __init__(self, root):
        self.root = root

    def directory(self, kind, report_id):
        if kind not in CATALOG or not re.fullmatch(re.escape(CATALOG[kind][0]) + REPORT_SUFFIX, report_id):
            raise FileNotFoundError("Unknown report")
        directory = inside(self.root, report_id)
        if not inside(directory, CATALOG[kind][1]).is_file():
            raise FileNotFoundError("Missing report")
        return directory

    def catalog(self):
        result = {kind: [] for kind in CATALOG}
        for kind, (prefix, _, _) in CATALOG.items():
            for candidate in self.root.glob(prefix + "*"):
                try:
                    report = self.read(kind, candidate.name)
                except REPORT_READ_ERRORS:
                    continue
                image_count = report["metadata"]["image_count"]
                if type(image_count) is not int or image_count < 1:
                    continue
                if kind == "evaluation" and any(
                    type(report["micro"][key]) is not int or report["micro"][key] < 0
                    for key in QUALITY[:5]
                ):
                    continue
                result[kind].append({key: report[key] for key in
                                     ("id", "source", "timestamp", "reported_at", "date_source", "metadata")})
            result[kind].sort(key=lambda report: (report["reported_at"], report["id"]), reverse=True)
        return result

    @staticmethod
    def provenance(report_id):
        timestamp = re.search(r"_(\d{8}-\d{6})$", report_id)
        return {"id": report_id, "source": f"outputs/{report_id}",
                "timestamp": timestamp[1] if timestamp else None}

    def qa_rows(self, directory):
        rows = csv_rows(inside(directory, "review_index.csv"), ("image", "comparison"),
                        ("gt_boxes", "predicted_boxes", "tp", "fp", "fn"), optional=True)
        result = []
        for index, row in enumerate(rows or []):
            path = PurePosixPath(row.pop("comparison"))
            expected = PurePosixPath("comparisons", row["image"])
            if path != expected or len(path.parts) != 2 or path.suffix.lower() not in {".jpg", ".png"}:
                raise ValueError("Invalid QA comparison path")
            try:
                available = inside(directory, *path.parts).is_file()
            except FileNotFoundError:
                available = False
            result.append(({**row, "artifact": f"image-{index}" if available else None}, path))
        return result

    def artifact(self, kind, report_id, artifact_id):
        directory = self.directory(kind, report_id)
        names = CATALOG[kind][2]
        if kind == "qa" and re.fullmatch(r"image-[0-9]{1,4}", artifact_id):
            rows = self.qa_rows(directory)
            index = int(artifact_id[6:])
            if index < len(rows) and rows[index][0]["artifact"] == artifact_id:
                return inside(directory, *rows[index][1].parts)
        if artifact_id in names:
            path = inside(directory, names[artifact_id])
            if path.is_file():
                return path
        raise FileNotFoundError("Missing artifact")

    def read(self, kind, report_id):
        directory = self.directory(kind, report_id)
        primary = CATALOG[kind][1]
        data = json_object(directory, primary)
        readers = {"evaluation": evaluation, "qa": self.qa, "calibration": calibration,
                   "validation": validation, "benchmark": benchmark}
        artifacts = [key for key, relative in CATALOG[kind][2].items() if inside(directory, relative).is_file()]
        report = {**self.provenance(report_id), "artifacts": artifacts, **readers[kind](directory, data)}
        date, source = report_date(data, report["timestamp"], inside(directory, primary))
        report.update(reported_at=date.isoformat(timespec="seconds"), date_source=source,
                      metadata=self.report_metadata(kind, directory, data, report))
        if kind == "evaluation":
            report["cohort_size"] = report["total_images"]
            report["can_select_images"] = self.evaluation_inputs(report) is not None
        return report

    def referenced_inference(self, path):
        path = safe_path(path)
        if path and path.startswith("outputs/") and path.endswith("/inference_summary.json"):
            try:
                parent, name = path.removeprefix("outputs/").rsplit("/", 1)
                return json_object(inside(self.root, parent), name, optional=True)
            except REPORT_READ_ERRORS:
                pass
        return {}

    def report_metadata(self, kind, directory, data, report):
        image_count = report.get("total_images")
        inference = {}
        thresholds = {}
        if kind == "evaluation":
            inference = data["configuration"].get("inference") or {}
        elif kind == "validation":
            config = json_object(directory, "validation_config.json")
            inference = config.get("inference") or {}
            counts = {row["total_images"] for row in report["rows"]}
            image_count = next(iter(counts)) if len(counts) == 1 else None
            thresholds = {row["configuration"]: row["global_threshold"] for row in report["rows"]}
        elif kind == "calibration":
            inference = data.get("inference") or {}
            thresholds = {"global": (report["global"] or {}).get("global_threshold"),
                          "per_class": (report["per_class"] or {}).get("global_threshold")}
        elif kind == "benchmark":
            inference = self.referenced_inference((data.get("inference_reference") or {}).get("file"))
            counts = [row["images"] for row in report["rows"]]
            image_count = sum(counts) if all(count is not None for count in counts) else None
        elif kind == "qa" and report["prediction"]:
            inference = self.referenced_inference(report["prediction"] + "/inference_summary.json")
        profile = report.get("confidence_profile") or confidence(
            data.get("confidence") if kind == "benchmark" else inference.get("confidence_profile"))
        if kind == "calibration":
            profile = report["per_class"]
        threshold = data.get("inference_confidence_threshold") if kind == "qa" else inference.get("confidence_threshold")
        return {"model": model_name(inference), "image_count": image_count, "confidence": number(threshold),
                "confidence_profile": profile, "thresholds": thresholds, "iou": report["iou"]}

    def evaluation_inputs(self, report):
        prediction = report["prediction"]
        ground_truth = report["ground_truth"]
        if not all(path and path.startswith("outputs/") for path in (prediction, ground_truth)):
            return None
        try:
            pred_dir = inside(self.root, prediction.removeprefix("outputs/"))
            gt_dir = inside(self.root, ground_truth.removeprefix("outputs/"))
            if (inside(pred_dir, "inference_summary.json").is_file() and inside(pred_dir, "labels").is_dir()
                    and inside(gt_dir, "gt_summary.json").is_file() and inside(gt_dir, "labels").is_dir()):
                return pred_dir, gt_dir
        except FileNotFoundError:
            return None
        return None

    def score_evaluation_subset(self, report, inputs, image_limit, mapper):
        pred_dir, gt_dir = inputs
        ground_truth, _ = read_ground_truth(gt_dir, mapper)
        if len(ground_truth) != report["cohort_size"]:
            raise ValueError("Ground truth count does not match the evaluation report")
        inference = read_inference_summary(pred_dir, mapper)
        predictions, has_confidence = read_predictions(pred_dir, list(ground_truth), mapper, inference)
        names = sorted(ground_truth, key=lambda name: (name.casefold(), name))[:image_limit]
        overall, classes, images, _ = score_dataset(
            {name: predictions[name] for name in names}, {name: ground_truth[name] for name in names},
            mapper, report["iou"], has_confidence,
        )
        return {**report, **overall, "classes": classes, "images": images, "artifacts": []}

    def qa(self, directory, data):
        return {"images": [row for row, _ in self.qa_rows(directory)],
                "total_images": number(data.get("total_images")), "iou": number(data.get("iou_threshold")),
                "ground_truth": safe_path(data.get("ground_truth_dir")),
                "prediction": safe_path(data.get("prelabels_dir")),
                "confidence_profile": confidence(data.get("confidence_profile"))}


def confidence(data):
    if not data:
        return None
    if data["mode"] not in {"global", "per_class"}:
        raise ValueError("Unknown threshold profile")
    return {"mode": data["mode"], "global_threshold": number(data.get("global_threshold")),
            "per_class": {name: number(value) for name, value in data.get("per_class", {}).items()}}


def evaluation(directory, data):
    config = data["configuration"]
    inference = config.get("inference") or {}
    return {**metrics(data, ("total_images", "images_without_predictions", "map50")),
            "micro": metrics(data["micro"], QUALITY), "macro": metrics(data.get("macro") or {}, ("precision", "recall", "f1")),
            "iou": number(config.get("iou_threshold")), "prediction": safe_path(config.get("prediction_run")),
            "ground_truth": safe_path(config.get("ground_truth_dir")),
            "inference": {**metrics(inference, ("confidence_threshold", "imgsz")),
                          "confidence_profile": confidence(inference.get("confidence_profile"))},
            "classes": csv_rows(inside(directory, "per_class_metrics.csv"), ("class_name",),
                                (*QUALITY, "ap50"), optional=True),
            "images": csv_rows(inside(directory, "per_image_metrics.csv"), ("image",), QUALITY, optional=True)}


def calibration(directory, data):
    selected = json_object(directory, "best_per_class_config.json")
    return {"total_images": len(data["calibration_images_sha256"]), "iou": number(data.get("iou_threshold")),
            "global": confidence(json_object(directory, "best_global_config.json").get("confidence")),
            "per_class": confidence(selected.get("confidence")), "class_selection": [
                {"class_name": row["class_name"], "uses_global_fallback": row.get("uses_global_fallback"),
                 **metrics(row, ("ground_truth_boxes", "selected_threshold"))}
                for row in selected.get("selection", [])],
            "sweep": csv_rows(inside(directory, "sweep_results.csv"), (), ("threshold", *QUALITY, "correction_cost"), optional=True)}


def validation(directory, data):
    config = json_object(directory, "validation_config.json")
    rows = csv_rows(inside(directory, "baseline_vs_calibrated.csv"), ("configuration",),
                    ("total_images", "global_threshold", *COST), optional=True)
    if rows is None:
        rows = [{"configuration": row["configuration"], **metrics(row, ("total_images", "global_threshold", *COST))}
                for row in data["overall"]]
    if sorted(row["configuration"] for row in rows) != ["baseline", "global", "per_class"]:
        raise ValueError("Calibration validation profiles are inconsistent")
    return {"rows": rows, "calibration_source": safe_path(config.get("calibration_run")),
            "ground_truth": safe_path(config.get("gt_dir")), "iou": number(config.get("iou_threshold")),
            "cost_weights": metrics(config.get("cost_weights") or {}, ("add", "delete")),
            "classes": csv_rows(inside(directory, "baseline_vs_calibrated_per_class.csv"),
                                ("configuration", "class_name"), ("threshold", *QUALITY, "correction_cost"), optional=True)}


def cvat_job_timing(directory):
    try:
        events = csv_rows(inside(directory, "cvat_working_time_events.csv"),
                          ("arm", "task_id", "job_id", "timestamp_utc"), ("cvat_working_time_ms",), optional=True)
    except REPORT_READ_ERRORS:
        return None
    if not events or {event["arm"] for event in events} != ARM_IDS:
        return None
    jobs = {arm: {event["job_id"] for event in events if event["arm"] == arm} for arm in ARM_IDS}
    tasks = {arm: {event["task_id"] for event in events if event["arm"] == arm} for arm in ARM_IDS}
    if (any(len(ids) != 1 for ids in (*jobs.values(), *tasks.values()))
            or len(set.union(*jobs.values())) != 2 or len(set.union(*tasks.values())) != 2):
        return None
    timestamps = set()
    totals = dict.fromkeys(ARM_IDS, 0)
    for event in events:
        duration = event["cvat_working_time_ms"]
        try:
            timestamp = datetime.fromisoformat(event["timestamp_utc"])
        except ValueError:
            return None
        identity = (event["job_id"], timestamp)
        if (type(duration) is not int or duration < 0 or timestamp.tzinfo is None or identity in timestamps
                or not all(re.fullmatch(r"[1-9][0-9]*", event[key]) for key in ("job_id", "task_id"))):
            return None
        timestamps.add(identity)
        totals[event["arm"]] += duration
    if not totals["manual"] or not totals["ai_assisted"]:
        return None
    return {"manual_seconds": totals["manual"] / 1000, "ai_assisted_seconds": totals["ai_assisted"] / 1000,
            "reduction_pct": (totals["manual"] - totals["ai_assisted"]) / totals["manual"] * 100}


def benchmark(directory, data):
    quality = csv_rows(inside(directory, "benchmark_comparison.csv"), ("arm",),
                       ("images", *QUALITY, *RATES), timing_fields=TIMES)
    if len(quality) != 2 or {row["arm"] for row in quality} != ARM_IDS:
        raise ValueError("Incomplete pilot results")
    time = data.get("time") or {}
    issues = metrics(time, ("synthetic_rows", "malformed_rows", "incomplete_rows"))
    issues["missing_images"] = len(time.get("missing_images") or [])
    timing_arms = time.get("by_arm")
    timing_valid = (isinstance(timing_arms, dict) and ARM_IDS <= timing_arms.keys() and not any(issues.values())
                    and all(row[key] is not None and row[key] >= 0 for row in quality for key in TIMES[:3]))
    for row in quality:
        if not timing_valid:
            row.update(dict.fromkeys(TIMES))
    correction = json_object(directory, "correction_summary.json", optional=True)
    comparability = json_object(directory, "dataset_comparability.json", optional=True)
    recall = json_object(directory, "recall_error_analysis.json", optional=True)
    before_after = data.get("before_after") or {}
    return {"status": data["status"], "rows": quality, "iou": number(data.get("evaluation_iou")),
            "pairs": len(comparability["pairs"]) if "pairs" in comparability else None,
            "small_box_area_px2": number(comparability.get("small_box_area_px2")),
            "timing": {"verified": timing_valid, "issues": issues,
                       "time_saved_pct": number(time.get("time_saved_pct")) if timing_valid else None},
            "cvat_job_timing": cvat_job_timing(directory),
            "correction": ({**metrics(correction, RATES), **metrics(correction["totals"],
                ("initial_boxes", "final_boxes", "unchanged", "adjusted", "relabelled", "adjusted_and_relabelled", "deleted", "added"))}
                if correction.get("available") else None),
            "before_after": {key: metrics(before_after.get(key) or {}, QUALITY) for key in ("initial", "final")},
            "small": {arm: metrics(recall.get(arm, {}).get("attributes", {}).get("small", {}), ("gt", "fn", "recall"))
                      for arm in sorted(ARM_IDS)}}
