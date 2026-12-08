"""Read existing pipeline reports through a fixed catalog of public artifacts."""

import csv
import json
from math import isfinite
from pathlib import PurePosixPath
import re

from src.dashboard_runs import inside
from src.evaluation_io import taxonomy_rows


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
        "plot-timing": "plots/total_seconds.png",
    }),
}
REPORT_SUFFIX = r"(?:_[0-9]{8}-[0-9]{6})?"
ARM_IDS = {"manual", "ai_assisted"}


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
            for candidate in sorted(self.root.glob(prefix + "*"), key=lambda path: path.name):
                try:
                    self.directory(kind, candidate.name)
                except FileNotFoundError:
                    continue
                result[kind].append(self.provenance(candidate.name))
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
        data = json_object(directory, CATALOG[kind][1])
        readers = {"evaluation": evaluation, "qa": self.qa, "calibration": calibration,
                   "validation": validation, "benchmark": benchmark}
        artifacts = [key for key, relative in CATALOG[kind][2].items() if inside(directory, relative).is_file()]
        return {**self.provenance(report_id), "artifacts": artifacts, **readers[kind](directory, data)}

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
            "correction": ({**metrics(correction, RATES), **metrics(correction["totals"],
                ("initial_boxes", "final_boxes", "unchanged", "adjusted", "relabelled", "adjusted_and_relabelled", "deleted", "added"))}
                if correction.get("available") else None),
            "before_after": {key: metrics(before_after.get(key) or {}, QUALITY) for key in ("initial", "final")},
            "small": {arm: metrics(recall.get(arm, {}).get("attributes", {}).get("small", {}), ("gt", "fn", "recall"))
                      for arm in sorted(ARM_IDS)}}
