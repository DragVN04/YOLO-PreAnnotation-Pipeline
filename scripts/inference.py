"""Generate YOLO pre-labels, confidence scores and a run summary for local images."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.confidence import ConfidencePolicy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
INPUT_DIR = RAW_ROOT / "bdd100k" / "images" / "100k" / "val"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "prelabels"
DEFAULT_MAX_IMAGES = 100


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than zero")
    return number


def confidence_threshold(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("confidence must be between 0 and 1")
    return number


def select_images(source: Path, formats: set[str], limit: int | None,
                  image_list: Path | None = None) -> tuple[list[Path], int]:
    """Return a deterministic list of selected images and the number available."""
    if not source.exists():
        raise FileNotFoundError(f"Image source does not exist: {source}")
    candidates = source.iterdir() if source.is_dir() else (source,)
    images = sorted(
        (path for path in candidates if path.is_file() and path.suffix[1:].lower() in formats),
        key=lambda path: (path.name.casefold(), path.name),
    )
    if not images:
        raise ValueError(f"No supported images found at: {source}")
    if image_list is None:
        selected = images[:limit]
    else:
        available = {image.name: image for image in images}
        names = image_list.read_text(encoding="utf-8-sig").splitlines()
        if not names or len(set(names)) != len(names) or any(name not in available for name in names):
            raise ValueError(f"{image_list}: expected unique, exact image filenames from {source}")
        selected = [available[name] for name in names]
    stems = Counter(path.stem.casefold() for path in selected)
    duplicates = sorted(stem for stem, count in stems.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate image stems would overwrite labels: {', '.join(duplicates[:5])}")
    return selected, len(images)


def export_predictions(results, images: list[Path], stage: Path, class_ids: dict[int, int],
                       policy: ConfidencePolicy | None = None) -> tuple:
    """Write one label file per image and stream one confidence row per label."""
    labels_dir = stage / "labels"
    labels_dir.mkdir()
    pending = set(images)
    class_counts = Counter()
    images_with_boxes = 0
    most_raw_boxes = 0

    with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image", "label_file", "label_line", "project_id", "confidence"))
        for result in results:
            image = Path(result.path).absolute()
            if image not in pending:
                raise ValueError(f"Unexpected or duplicate inference result: {image}")
            pending.remove(image)
            label_path = labels_dir / f"{image.stem}.txt"
            relative_label = label_path.relative_to(stage).as_posix()
            lines = []
            boxes = result.boxes
            if boxes is not None and len(boxes):
                most_raw_boxes = max(most_raw_boxes, len(boxes))
                for coco_id, coords, confidence in zip(
                    boxes.cls.int().cpu().tolist(),
                    boxes.xywhn.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    strict=True,
                ):
                    if coco_id not in class_ids:
                        raise ValueError(f"Model returned COCO ID {coco_id} outside the configured classes")
                    project_id = class_ids[coco_id]
                    if policy is not None and not policy.accepts(project_id, confidence):
                        continue
                    coordinates = " ".join(f"{value:.6f}" for value in coords)
                    lines.append(f"{project_id} {coordinates}\n")
                    writer.writerow((image.name, relative_label, len(lines), project_id, repr(confidence)))
                    class_counts[project_id] += 1
            label_path.write_text("".join(lines), encoding="utf-8")
            images_with_boxes += bool(lines)

    if pending:
        examples = ", ".join(path.name for path in sorted(pending)[:5])
        raise ValueError(f"Could not read or process {len(pending)} selected image(s): {examples}")
    return class_counts, images_with_boxes, most_raw_boxes


class InferenceEngine:
    """Load YOLO once and write the same prediction format for each batch of work."""

    def __init__(self, weights, mapper, *, imgsz, batch, device, conf, policy=None):
        if weights.suffix.lower() != ".pt" or not weights.is_file():
            raise ValueError(f"Expected an existing local .pt checkpoint: {weights}")
        import torch
        from ultralytics import YOLO, __version__ as ultralytics_version

        self.weights = weights
        self.mapper = mapper
        self.imgsz = imgsz
        self.batch = batch
        self.policy = policy
        self.class_ids = {entry.model_id: entry.project_id for entry in mapper.classes}
        self.conf = conf if policy is None else policy.minimum(list(self.class_ids.values()))
        self.device = device if device != "auto" else ("0" if torch.cuda.is_available() else "cpu")
        self.ultralytics_version = ultralytics_version
        self.torch_version = str(torch.__version__)
        with weights.open("rb") as handle:
            self.weights_sha256 = file_digest(handle, "sha256").hexdigest()
        self.model = YOLO(str(weights))
        if self.model.task != "detect":
            raise ValueError(f"Expected detection weights, got model task {self.model.task!r}")
        name_errors = mapper.validate_model_names(self.model.names)
        if name_errors:
            raise ValueError(f"Checkpoint classes do not match the COCO taxonomy: {'; '.join(name_errors[:5])}")

    def predict(self, images, stage):
        started = perf_counter()
        manifest = stage / "input.tmp.txt"
        manifest.write_text("\n".join(str(image) for image in images), encoding="utf-8")
        (stage / "images.txt").write_text("\n".join(image.name for image in images) + "\n", encoding="utf-8")
        try:
            results = self.model.predict(
                source=str(manifest), classes=list(self.class_ids), conf=self.conf, imgsz=self.imgsz,
                batch=self.batch, stream=True, device=self.device, save=False, verbose=False,
            )
            try:
                class_counts, images_with_boxes, most_raw_boxes = export_predictions(
                    results, images, stage, self.class_ids, self.policy)
            finally:
                results.close()
        finally:
            manifest.unlink(missing_ok=True)

        predictor = self.model.predictor
        backend = predictor.model
        head = self.model.model.model[-1]
        postprocess = {key: getattr(predictor.args, key) for key in ("iou", "max_det", "agnostic_nms", "classes",
                                                                    "augment", "rect")}
        postprocess.update(end2end=bool(getattr(backend, "end2end", False)), fp16=bool(backend.fp16),
                           head_max_det=getattr(head, "max_det", None),
                           head_agnostic_nms=bool(getattr(head, "agnostic_nms", False)))
        if self.policy and len({self.policy.threshold(class_id) for class_id in self.class_ids.values()}) > 1 and (
            postprocess["fp16"] or postprocess["agnostic_nms"] or postprocess["head_agnostic_nms"]
            or most_raw_boxes >= postprocess["max_det"]
        ):
            raise ValueError("Mixed per-class confidence requires FP32 class-aware postprocessing and a nonbinding max_det")
        return {
            "weights": str(self.weights),
            "taxonomy_version": self.mapper.metadata["taxonomy_version"],
            "device": self.device,
            "confidence_threshold": self.conf,
            "confidence_export": "unrounded",
            "confidence_profile": self.policy.config(self.mapper) if self.policy else None,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "ultralytics_version": self.ultralytics_version,
            "torch_version": self.torch_version,
            "weights_sha256": self.weights_sha256,
            "postprocess": postprocess,
            "images_processed": len(images),
            "images_with_predictions": images_with_boxes,
            "images_without_predictions": len(images) - images_with_boxes,
            "total_predictions": sum(class_counts.values()),
            "classes": [
                {"project_id": entry.project_id, "bdd_name": entry.bdd_name,
                 "model_name": entry.model_name, "predictions": class_counts[entry.project_id]}
                for entry in self.mapper.classes
            ],
            "wall_time_seconds": round(perf_counter() - started, 3),
        }


def run(args: argparse.Namespace) -> dict:
    from src.confidence import load_policy
    from src.taxonomy_mapper import TaxonomyMapper

    source, weights, output = (path.resolve() for path in (args.source, args.weights, args.output_dir))
    if not source.exists():
        raise FileNotFoundError(f"Image source does not exist: {source}")
    if output.is_relative_to(RAW_ROOT.resolve()) or (source.is_dir() and output.is_relative_to(source)):
        raise ValueError(f"Output must be outside data/raw and the source directory: {output}")
    if output.exists():
        raise FileExistsError(f"Output already exists. Choose a new --output-dir: {output}")

    from ultralytics.data.utils import IMG_FORMATS

    limit = None if args.all_images else args.max_images
    image_list = getattr(args, "image_list", None)
    images, available = select_images(source, IMG_FORMATS, limit, image_list)
    mapper = TaxonomyMapper()
    config_path = getattr(args, "confidence_config", None)
    policy = load_policy(config_path, mapper) if config_path else None
    started = perf_counter()
    engine = InferenceEngine(weights, mapper, imgsz=args.imgsz, batch=args.batch,
                             device=args.device, conf=args.conf, policy=policy)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "prelabels"
        stage.mkdir()
        summary = engine.predict(images, stage)
        summary.update(source=str(source), max_images=limit if image_list is None else len(images),
                       images_available=available, wall_time_seconds=round(perf_counter() - started, 3))
        (stage / "inference_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        stage.rename(output)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT_DIR, help="Local image or directory of images.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "yolo26n.pt", help="Local YOLO26 .pt file.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="New directory for this run.")
    confidence = parser.add_mutually_exclusive_group()
    confidence.add_argument("--conf", type=confidence_threshold, default=0.25)
    confidence.add_argument("--confidence-config", type=Path, help="Apply the selected global or per-class YAML policy.")
    parser.add_argument("--imgsz", type=positive_int, default=1280)
    parser.add_argument("--batch", type=positive_int, default=8)
    parser.add_argument("--device", default="auto", help="auto, cpu or a CUDA device index.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--max-images", type=positive_int, default=DEFAULT_MAX_IMAGES,
        help=f"Maximum images to process (default {DEFAULT_MAX_IMAGES}).",
    )
    selection.add_argument("--all-images", action="store_true", help="Run on every image in the source.")
    selection.add_argument("--image-list", type=Path, help="UTF-8 manifest with one exact source filename per line.")
    args = parser.parse_args()
    try:
        summary = run(args)
    except ImportError as error:
        parser.exit(1, f"Thiếu thư viện inference. Cài PyYAML, Ultralytics và PyTorch trong môi trường chạy. {error}\n")
    except (OSError, ValueError, RuntimeError, TypeError, EOFError, pickle.UnpicklingError) as error:
        parser.exit(1, f"Inference thất bại. {error}\n")

    print(f"Đã xử lý {summary['images_processed']}/{summary['images_available']} ảnh, "
          f"{summary['total_predictions']} bbox, {summary['images_without_predictions']} ảnh không có bbox.")
    print(f"Kết quả tại {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(PROJECT_ROOT))
    raise SystemExit(main())
