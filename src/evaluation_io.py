"""Read the pipeline's inference artifacts and validate YOLO evaluation inputs."""

import csv
import json
import logging
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from src.taxonomy_mapper import TaxonomyMapper


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PREDICTIONS_DIR = ROOT / "outputs" / "prelabels_100"
GROUND_TRUTH_DIR = ROOT / "outputs" / "ground_truth"
LOGGER = logging.getLogger(__name__)
Coordinates = tuple[float, float, float, float]


@dataclass(frozen=True)
class Box:
    """A project class and normalized XYXY coordinates in an image."""

    class_id: int
    xyxy: Coordinates
    confidence: float | None = None


def display_path(path: Path) -> str:
    resolved = path.resolve()
    return (resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved).as_posix()


def taxonomy_rows(mapper: TaxonomyMapper) -> list[dict]:
    return [asdict(entry) for entry in mapper.classes]


def read_json_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def staged_output(output: Path, *protected: Path) -> Iterator[Path]:
    """Publish a complete result directory and preserve existing artifacts."""
    output = output.resolve()
    for path in (RAW_DIR, *protected):
        if output.is_relative_to(path.resolve()):
            raise ValueError(f"Output directory overlaps a protected input: {output}")
    if output.exists():
        raise FileExistsError(f"Output already exists. Choose a new --output-dir: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        yield stage
        stage.rename(output)


def read_inference_summary(directory: Path, mapper: TaxonomyMapper) -> dict:
    path = directory / "inference_summary.json"
    summary = read_json_object(path)
    count = summary.get("images_processed")
    if type(count) is not int or count < 1:
        raise ValueError(f"{path}: expected a positive images_processed count")
    if summary.get("taxonomy_version") != mapper.metadata["taxonomy_version"]:
        raise ValueError(f"{path}: inference taxonomy version differs from the configured taxonomy")
    classes = summary.get("classes")
    if not isinstance(classes, list) or any(not isinstance(row, dict) for row in classes):
        raise ValueError(f"{path}: expected an array of inference classes")
    actual = [(row.get("project_id"), row.get("bdd_name"), row.get("model_name")) for row in classes]
    expected = [(row.project_id, row.bdd_name, row.model_name) for row in mapper.classes]
    if actual != expected:
        raise ValueError(f"{path}: inference class mapping differs from the configured taxonomy")
    return summary


def check_inventory(expected: set[str], actual: set[str], location: Path) -> None:
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(f"{location}: missing ({len(missing)}): {', '.join(missing)} | "
                         f"unexpected ({len(unexpected)}): {', '.join(unexpected)}")


def label_inventory(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir() if path.suffix.lower() == ".txt" and path.is_file()}


def image_label_names(images: list[str]) -> dict[str, str]:
    labels = {}
    used = set()
    for image in images:
        path = Path(image)
        if path.name != image or not path.suffix or '/' in image or '\\' in image:
            raise ValueError(f"Expected a plain image filename, got {image!r}")
        label = f"{path.stem}.txt"
        if label.casefold() in used:
            raise ValueError(f"Duplicate image name or stem: {image}")
        used.add(label.casefold())
        labels[image] = label
    return labels


def read_yolo_labels(path: Path, class_ids: set[int]) -> dict[int, Box]:
    """Read five-column YOLO labels keyed by their physical one-based line number."""
    boxes = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            class_text, *values = line.split()
            class_id = int(class_text)
            if class_id not in class_ids:
                raise ValueError(f"unknown project class ID {class_id}")
            xc, yc, width, height = map(float, values)
            if not all(isfinite(value) and 0 <= value <= 1 for value in (xc, yc, width, height)):
                raise ValueError("YOLO coordinates must be finite and within [0, 1]")
            x1, y1, x2, y2 = xc - width / 2, yc - height / 2, xc + width / 2, yc + height / 2
            # Inference exports six decimals. Allow only the rounding error at image edges.
            if min(x1, y1) < -1e-6 or max(x2, y2) > 1 + 1e-6:
                raise ValueError("box extends beyond image bounds")
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
            if x1 >= x2 or y1 >= y2:
                raise ValueError("box must have positive area")
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        boxes[number] = Box(class_id, (x1, y1, x2, y2))
    return boxes


def join_confidence(path: Path, labels: dict[str, str], boxes: dict[str, dict[int, Box]],
                    *, require_complete: bool = True) -> None:
    """Validate confidence references and attach scores to the requested images in boxes."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        fields = {"image", "label_file", "label_line", "project_id", "confidence"}
        if (reader.fieldnames is None or not fields.issubset(reader.fieldnames)
                or len(set(reader.fieldnames)) != len(reader.fieldnames)):
            raise ValueError(f"{path}: missing required confidence columns")
        seen = set()
        for row in reader:
            try:
                if None in row or any(row[key] is None for key in fields):
                    raise ValueError("malformed confidence row")
                image = row["image"]
                if row["label_file"] != f"labels/{labels[image]}":
                    raise ValueError("label_file does not match the image")
                if image not in boxes:
                    continue
                line = int(row["label_line"])
                box = boxes[image][line]
                if int(row["project_id"]) != box.class_id or (image, line) in seen:
                    raise ValueError("class mismatch or duplicate confidence row")
                seen.add((image, line))
                if not row["confidence"].strip() and not require_complete:
                    continue
                confidence = float(row["confidence"])
                if not 0 <= confidence <= 1:
                    raise ValueError("confidence must be finite and within [0, 1]")
                boxes[image][line] = Box(box.class_id, box.xyxy, confidence)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid confidence reference or score ({error})") from error

    missing = [f"{image}:{line}" for image, rows in boxes.items()
               for line, box in rows.items() if box.confidence is None]
    if require_complete and missing:
        raise ValueError(f"{path}: missing confidence for {len(missing)} label lines: {', '.join(missing[:10])}")


def read_predictions(directory: Path, images: list[str], mapper: TaxonomyMapper,
                     summary: dict) -> tuple[dict[str, list[Box]], bool]:
    """Check the inference inventory and join confidence by image, line and class."""
    label_dir = directory / "labels"
    labels = image_label_names(images)
    check_inventory(set(labels.values()), label_inventory(label_dir), label_dir)
    if len(labels) != summary["images_processed"]:
        raise ValueError(f"{directory}: {len(labels)} images differ from inference summary count "
                         f"{summary['images_processed']}")
    class_ids = {entry.project_id for entry in mapper.classes}
    boxes = {image: read_yolo_labels(label_dir / label, class_ids) for image, label in labels.items()}
    counts = Counter(box.class_id for rows in boxes.values() for box in rows.values())
    with_boxes = sum(bool(rows) for rows in boxes.values())
    expected = {"images_with_predictions": with_boxes, "images_without_predictions": len(boxes) - with_boxes,
                "total_predictions": sum(counts.values())}
    if any(summary.get(key) != value for key, value in expected.items()) or any(
        row.get("predictions") != counts[row["project_id"]] for row in summary["classes"]
    ):
        raise ValueError(f"{directory}: prediction counts differ from inference_summary.json")

    scores = directory / "predictions.csv"
    has_confidence = scores.exists()
    if has_confidence:
        join_confidence(scores, labels, boxes)
    else:
        LOGGER.warning("Missing %s. Using label order and disabling AP50/mAP50.", scores)
    return {image: list(rows.values()) for image, rows in boxes.items()}, has_confidence
