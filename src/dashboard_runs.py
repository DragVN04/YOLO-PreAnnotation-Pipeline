"""Read dashboard snapshots and prepare downloads from validated run files."""

from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageOps

from src.cvat_archives import write_image_archive, write_yolo_archive
from src.evaluation_io import image_label_names, join_confidence, read_yolo_labels


IMAGE_FORMATS = {"jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"}
TIFF_FORMATS = {".tif", ".tiff"}


def inside(root: Path, *parts: str) -> Path:
    """Resolve a repository-owned path without following links outside its root."""
    try:
        path = root.joinpath(*parts).resolve()
        allowed = path.is_relative_to(root.resolve())
    except RuntimeError as error:
        raise FileNotFoundError("Invalid artifact path") from error
    if not allowed:
        raise FileNotFoundError("Artifact path outside its root")
    return path


@lru_cache(maxsize=8)
def read_inventory(manifest, version):
    names = manifest.read_text(encoding="utf-8-sig").splitlines()
    labels = image_label_names(names)
    if not names or any(
        ":" in name or "\x00" in name or Path(name).suffix[1:].lower() not in IMAGE_FORMATS for name in names
    ):
        raise ValueError("Invalid run image manifest")
    return names, labels


@lru_cache(maxsize=8)
def read_score_index(path, version):
    return json.loads(path.read_text(encoding="utf-8"))


class RunFiles:
    def __init__(self, root: Path, mapper):
        self.root = root
        self.mapper = mapper
        self.classes = {row.project_id: row.bdd_name for row in mapper.classes}
        manifest = inside(root, "prelabels", "images.txt")
        self.names, self.labels = read_inventory(manifest, manifest.stat().st_mtime_ns)

    def name(self, image_id: int):
        if not 0 <= image_id < len(self.names):
            raise FileNotFoundError("Image does not belong to the run")
        return self.names[image_id]

    def image(self, name):
        return inside(self.root, "images", name)

    def label(self, name):
        return inside(self.root, "prelabels", "labels", self.labels[name])

    def dimensions(self, name):
        with Image.open(self.image(name)) as image:
            width, height = image.size
            return (height, width) if image.getexif().get(274) in (5, 6, 7, 8) else (width, height)

    def detections(self, name):
        boxes = {name: read_yolo_labels(self.label(name), set(self.classes))}
        scores = inside(self.root, "prelabels", "predictions.csv")
        score_index = inside(self.root, "prelabels", "score_index.json")
        if score_index.is_file():
            chunk = read_score_index(score_index, score_index.stat().st_mtime_ns).get(name)
            if not isinstance(chunk, str) or not chunk.isdecimal():
                raise ValueError("Invalid score index")
            scores = inside(self.root, "chunks", chunk, "predictions.csv")
        if scores.is_file():
            join_confidence(scores, self.labels, boxes, require_complete=False)
        width, height = self.dimensions(name)
        return {"name": name, "width": width, "height": height, "detections": [
            {"line": line, "project_id": box.class_id, "class_name": self.classes[box.class_id],
             "confidence": box.confidence, "bbox_xyxy": [
                 value * axis for value, axis in zip(box.xyxy, (width, height, width, height))
             ]}
            for line, box in boxes[name].items()
        ]}

    def export(self, target, kind, names=None):
        names = self.names if names is None else names
        images = inside(self.root, "images")
        for name in names:
            if not self.image(name).is_file():
                raise FileNotFoundError("Missing snapshot image")
            read_yolo_labels(self.label(name), set(self.classes))
        if kind == "cvat":
            write_yolo_archive(target, images, names, lambda name: self.label(name).read_bytes(), self.mapper)
        elif kind == "images":
            write_image_archive(target, images, names)
        else:
            with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr("classes.txt", "\n".join(self.classes.values()) + "\n")
                archive.writestr("images.txt", "\n".join(names) + "\n")
                for name in names:
                    archive.write(self.label(name), "labels/" + self.labels[name])


def tiff_preview(path: Path) -> bytes:
    with Image.open(path) as image, BytesIO() as buffer:
        ImageOps.exif_transpose(image).convert("RGB").save(buffer, "PNG")
        return buffer.getvalue()
