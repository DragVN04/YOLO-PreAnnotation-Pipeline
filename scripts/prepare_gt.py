"""Prepare BDD100K Ground Truth for the images in an existing inference run."""

import argparse
import logging
from collections import Counter
from collections.abc import Iterator
from math import isfinite
from pathlib import Path

import ijson
from PIL import Image

from src.evaluation_io import (
    GROUND_TRUTH_DIR, PREDICTIONS_DIR, RAW_DIR, Coordinates, check_inventory, display_path,
    image_label_names, label_inventory, read_inference_summary, read_predictions, staged_output,
    taxonomy_rows, write_json,
)
from src.taxonomy_mapper import DEFAULT_CONFIG, MappingStatus, TaxonomyMapper


DEFAULT_ANNOTATIONS = RAW_DIR / "bdd100k" / "labels" / "bdd100k_labels_images_val.json"
LOGGER = logging.getLogger(__name__)
NON_DETECTION_CATEGORIES = {"lane", "drivable area"}


def select_run_images(directory: Path, source: Path, expected_count: int) -> dict[str, Path]:
    """Recover the cohort from actual output labels, including empty files."""
    label_dir = directory / "labels"
    labels = label_inventory(label_dir)
    if len(labels) != expected_count:
        raise ValueError(f"{label_dir}: found {len(labels)} prediction files, expected {expected_count}")
    paths = source.iterdir() if source.is_dir() else (source,)
    selected = {path.name: path for path in paths
                if f"{path.stem}.txt" in labels and path.is_file()}
    names = sorted(selected, key=lambda name: (name.casefold(), name))
    check_inventory(labels, set(image_label_names(names).values()), source)
    return {name: selected[name] for name in names}


def iter_bdd_records(path: Path) -> Iterator[dict]:
    """Stream and validate the top-level BDD100K image records."""
    with path.open("rb") as source:
        while chunk := source.read(4096):
            prefix = chunk.lstrip()
            if prefix:
                break
        else:
            raise ValueError(f"{path}: annotation JSON is empty")
        if not prefix.startswith(b"["):
            raise ValueError(f"{path}: expected a top-level BDD100K annotation array")
        source.seek(0)
        for record in ijson.items(source, "item", use_float=True):
            if not isinstance(record, dict) or not isinstance(record.get("name"), str):
                raise ValueError(f"{path}: annotation record has no valid image name")
            yield record


def read_annotations(path: Path, names: set[str]) -> dict[str, list]:
    """Require exactly one explicit labels array per selected BDD100K image."""
    found = {}
    invalid = []
    seen = set()
    for record in iter_bdd_records(path):
        name = record["name"]
        if name not in names:
            continue
        if name in seen:
            raise ValueError(f"{path}: duplicate annotation for {name}")
        seen.add(name)
        labels = record.get("labels")
        if isinstance(labels, list):
            found[name] = labels
        else:
            invalid.append(name)

    missing = sorted(names - seen)
    if missing or invalid:
        raise ValueError(f"{path}: missing annotation records ({len(missing)}): {', '.join(missing)} | "
                         f"missing or invalid labels arrays ({len(invalid)}): {', '.join(sorted(invalid))}")
    return found


def normalize_box(box: object, width: int, height: int) -> Coordinates:
    """Validate pixel XYXY against the image and return normalized YOLO XYWH."""
    if not isinstance(box, dict):
        raise ValueError("missing or invalid box2d")
    coordinates = [box.get(key) for key in ("x1", "y1", "x2", "y2")]
    if any(type(value) not in (int, float) or not isfinite(value) for value in coordinates):
        raise ValueError("box2d must contain finite x1, y1, x2, y2 values")
    x1, y1, x2, y2 = coordinates
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"invalid box2d {coordinates} for {width}x{height} image")
    return (x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height


def convert_labels(name: str, labels: list, size: tuple[int, int], mapper: TaxonomyMapper,
                   excluded_counts: Counter) -> list[tuple[int, Coordinates]]:
    """Convert in-scope boxes and count known excluded categories."""
    converted = []
    for index, label in enumerate(labels, start=1):
        try:
            if not isinstance(label, dict):
                raise ValueError("label must be an object")
            category = label.get("category")
            result = mapper.map_bdd(category)
            if result.entry is not None:
                converted.append((result.entry.project_id, normalize_box(label.get("box2d"), *size)))
            elif result.status is MappingStatus.OUT_OF_SCOPE or (
                isinstance(category, str) and category in NON_DETECTION_CATEGORIES and "box2d" not in label
            ):
                excluded_counts[category] += 1
            else:
                raise ValueError(f"unknown or invalid annotation category {category!r}")
        except ValueError as error:
            raise ValueError(f"{name}, annotation {index}: {error}") from error
    return converted


def prepare_ground_truth(pred_dir: Path, annotation_json: Path, output_dir: Path,
                         mapper: TaxonomyMapper, expected_count: int = 100,
                         image_source: Path | None = None) -> dict:
    """Validate the inference cohort and publish YOLO labels plus its image manifest."""
    inference = read_inference_summary(pred_dir, mapper)
    if inference["images_processed"] != expected_count:
        raise ValueError(f"Expected {expected_count} inference images, found {inference['images_processed']}")
    if image_source is None:
        source = inference.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError("Inference summary has no image source. Provide --images-dir.")
        image_source = Path(source)
    images = select_run_images(pred_dir, image_source, expected_count)
    read_predictions(pred_dir, list(images), mapper, inference)

    LOGGER.info("Reading %s for %d inference images", annotation_json, len(images))
    annotations = read_annotations(annotation_json, set(images))
    manifest, counts, image_counts, excluded = [], Counter(), Counter(), Counter()
    source_dir = image_source if image_source.is_dir() else image_source.parent
    with staged_output(output_dir, pred_dir, source_dir) as output:
        labels_dir = output / "labels"
        labels_dir.mkdir()
        for name, path in images.items():
            with Image.open(path) as image:
                width, height = image.size
            boxes = convert_labels(name, annotations[name], (width, height), mapper, excluded)
            class_ids = [class_id for class_id, _ in boxes]
            counts.update(class_ids)
            image_counts.update(set(class_ids))
            manifest.append({"image": name, "width": width, "height": height, "boxes": len(boxes)})
            lines = [f"{class_id} " + " ".join(f"{value:.12g}" for value in coords) + "\n"
                     for class_id, coords in boxes]
            (labels_dir / f"{path.stem}.txt").write_text("".join(lines), encoding="utf-8")

        summary = {
            "prediction_run": display_path(pred_dir),
            "source_images": display_path(image_source),
            "annotation_json": display_path(annotation_json),
            "taxonomy_version": mapper.metadata["taxonomy_version"],
            "taxonomy": taxonomy_rows(mapper),
            "total_images": len(manifest),
            "images_without_ground_truth_boxes": sum(row["boxes"] == 0 for row in manifest),
            "total_ground_truth_boxes": sum(counts.values()),
            "excluded_annotations_by_category": dict(sorted(excluded.items())),
            "classes": [{"project_id": entry.project_id, "class_name": entry.bdd_name,
                         "images_with_boxes": image_counts[entry.project_id], "boxes": counts[entry.project_id]}
                        for entry in mapper.classes],
            "images": manifest,
        }
        write_json(output / "gt_summary.json", summary)
    LOGGER.info("Prepared %d images and %d Ground Truth boxes at %s",
                summary["total_images"], summary["total_ground_truth_boxes"], output_dir)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--annotation-json", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--images-dir", type=Path, help="Override the inference summary's image source.")
    parser.add_argument("--output-dir", type=Path, default=GROUND_TRUTH_DIR)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--expected-images", type=int, default=100)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        prepare_ground_truth(args.pred_dir, args.annotation_json, args.output_dir,
                             TaxonomyMapper(args.taxonomy), args.expected_images, args.images_dir)
    except (OSError, ValueError, ijson.JSONError) as error:
        LOGGER.error("Ground Truth preparation failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
