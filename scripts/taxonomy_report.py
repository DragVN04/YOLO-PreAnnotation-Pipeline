"""Stream the BDD100K detection labels and write the V1 taxonomy reports."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import ijson

from src.taxonomy_mapper import DEFAULT_CONFIG, MappingStatus, TaxonomyMapper


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "raw" / "bdd100k"
REPORT_DIR = ROOT / "reports" / "taxonomy"
SPLITS = ("train", "val")
CSV_FIELDS = ("split", "bdd_name", "status", "project_id", "model_name", "model_id",
              "bbox_count", "person_evaluation_ignore")


def _display_path(path: Path) -> str:
    path = path.resolve()
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def summarize_split(path: Path, split: str, mapper: TaxonomyMapper, image_names: set[str]) -> dict:
    """Count each label with a box2d key in one pass, without loading all records."""
    records = matched = 0
    counts = Counter()
    for entry in mapper.classes:
        counts[MappingStatus.MAPPED, entry.bdd_name] = 0
    for name in mapper.bdd_out_of_scope:
        counts[MappingStatus.OUT_OF_SCOPE, name] = 0

    try:
        with path.open("rb") as source:
            prefix = b""
            while chunk := source.read(4096):
                prefix = chunk.lstrip(b" \t\r\n")
                if prefix:
                    break
            if not prefix.startswith(b"["):
                raise ValueError("label JSON must be a top-level array")
            source.seek(0)

            for records, record in enumerate(ijson.items(source, "item", use_float=True), start=1):
                if not isinstance(record, dict) or not isinstance(record.get("name"), str):
                    raise ValueError("each record must be an object with an image name")
                matched += record["name"] in image_names
                labels = record.get("labels", [])
                if not isinstance(labels, list):
                    raise ValueError("labels must be an array")
                for obj in labels:
                    if not isinstance(obj, dict):
                        raise ValueError("each label must be an object")
                    if "box2d" not in obj:
                        continue
                    name = obj.get("category")
                    status = mapper.map_bdd(name).status
                    if status is MappingStatus.INVALID:
                        name = (json.dumps(name, ensure_ascii=False, sort_keys=True)
                                if "category" in obj else "<missing>")
                    counts[status, name] += 1
    except (ijson.JSONError, ValueError, OSError) as error:
        raise ValueError(f"{path} (record {records}): {error}") from error

    totals = dict.fromkeys(MappingStatus, 0)
    rows = []
    ignore_classes = mapper.policy["person_evaluation_ignore_bdd_classes"]
    for (status, name), count in counts.items():
        totals[status] += count
        entry = mapper.map_bdd(name).entry if status is MappingStatus.MAPPED else None
        rows.append({
            "split": split,
            "bdd_name": name,
            "status": status,
            "project_id": entry.project_id if entry else None,
            "model_name": entry.model_name if entry else None,
            "model_id": entry.model_id if entry else None,
            "bbox_count": count,
            "person_evaluation_ignore": name in ignore_classes,
        })
    return {
        "label_file": _display_path(path),
        "records": records,
        "records_with_local_image": matched,
        "bbox_total": sum(totals.values()),
        "bbox_totals_by_status": totals,
        "classes": rows,
    }


def find_local_weights(mapper: TaxonomyMapper) -> list[Path]:
    """Find canonical YOLO detection checkpoints under the project root and models/."""
    pattern = f"{mapper.metadata['model_family'].lower()}[nsmlx].pt"
    candidates = list(ROOT.glob(pattern)) + list((ROOT / "models").rglob(pattern))
    return sorted({path.resolve() for path in candidates if path.is_file()})


def check_local_weights(paths: list[Path], mapper: TaxonomyMapper) -> dict:
    """Check class metadata using existing .pt files, without running predictions."""
    if not paths:
        return {"status": "SKIPPED_NO_LOCAL_WEIGHTS", "weights": []}

    checks = []
    for path in paths:
        path = path.absolute()
        check = {"path": _display_path(path)}
        try:
            if path.suffix.lower() != ".pt" or not path.is_file():
                raise ValueError("Expected a local .pt checkpoint")
            os.environ["YOLO_AUTOINSTALL"] = "false"
            from ultralytics import YOLO

            model = YOLO(str(path))
            discrepancies = mapper.validate_model_names(model.names)
            if model.task != "detect":
                discrepancies.insert(0, f"Expected detection weights, got task {model.task!r}")
            check["status"] = "MISMATCH" if discrepancies else "MATCH"
            check["errors"] = discrepancies
        except Exception as error:
            check["status"] = "ERROR"
            check["errors"] = [f"{type(error).__name__}: {error}"]
        checks.append(check)

    statuses = {check["status"] for check in checks}
    return {
        "status": next(status for status in ("ERROR", "MISMATCH", "MATCH") if status in statuses),
        "weights": checks,
    }


def build_report(data_root: Path, mapper: TaxonomyMapper, weights: list[Path]) -> dict:
    """Summarize train/val labels and record the optional model metadata check."""
    image_names = {path.name for path in (data_root / "images").rglob("*.jpg")}
    splits = {}
    for split in SPLITS:
        label_path = data_root / "labels" / f"bdd100k_labels_images_{split}.json"
        splits[split] = summarize_split(label_path, split, mapper, image_names)
    return {
        **mapper.metadata,
        "counting_scope": "All label-file records; labels are counted when the box2d key is present.",
        "policy": dict(mapper.policy),
        "model_names_check": check_local_weights(weights, mapper),
        "splits": splits,
    }


def write_reports(report: dict, directory: Path) -> None:
    """Prepare both outputs before replacing the existing report files."""
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp_dir:
        json_path = Path(temp_dir) / "mapping_report.json"
        csv_path = Path(temp_dir) / "mapping_report.csv"
        with json_path.open("w", encoding="utf-8", newline="\n") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
        with csv_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for split in report["splits"].values():
                writer.writerows(split["classes"])
        json_path.replace(directory / json_path.name)
        csv_path.replace(directory / csv_path.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--weights", type=Path, action="append", help="Existing .pt path. Repeat to check multiple files.")
    args = parser.parse_args()
    try:
        mapper = TaxonomyMapper(args.config)
        if REPORT_DIR.resolve().is_relative_to((ROOT / "data" / "raw").resolve()):
            raise ValueError("The report directory must be outside data/raw")
        weights = args.weights if args.weights is not None else find_local_weights(mapper)
        report = build_report(args.data_root, mapper, weights)
        write_reports(report, REPORT_DIR)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")

    for name, split in report["splits"].items():
        totals = ", ".join(f"{status}={count:,}" for status, count in split["bbox_totals_by_status"].items())
        print(f"{name}: {split['bbox_total']:,} bbox ({totals})")
    model_status = report["model_names_check"]["status"]
    print(f"Model names: {model_status}")
    print(f"Reports: {REPORT_DIR}")
    return int(model_status in {"ERROR", "MISMATCH"})


if __name__ == "__main__":
    raise SystemExit(main())
