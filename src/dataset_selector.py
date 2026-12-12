"""Discover server-owned dataset sources and freeze a reproducible image selection."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
from random import Random
import re
from zipfile import ZipFile

from src.cvat_archives import IMAGE_PREFIX
from src.dashboard_runs import IMAGE_FORMATS, inside


@dataclass(frozen=True)
class DatasetSource:
    label: str
    path: Path
    split: str
    ground_truth: Path | None = None
    archive: bool = False

    def metadata(self, key, count):
        return {"id": key, "label": self.label, "split": self.split, "image_count": count,
                "max_images": count, "available": count > 0,
                "ground_truth_available": bool(self.ground_truth and self.ground_truth.is_file())}


def available_sources(project, local_path=None):
    bdd = project / "data/raw/bdd100k"
    images = bdd / "images/100k"
    sources = {
        "val": DatasetSource("BDD100K · Validation", images / "val", "validation",
                             bdd / "labels/bdd100k_labels_images_val.json"),
        "train": DatasetSource("BDD100K · Train", images / "train", "train",
                               bdd / "labels/bdd100k_labels_images_train.json"),
        "test": DatasetSource("BDD100K · Test", images / "test", "test"),
        "pilot": DatasetSource("BDD100K · Pilot", project / "outputs/cvat_pilot/ai_assisted_images.zip",
                               "pilot", project / "outputs/calibration_inputs/validation_gt/gt_summary.json",
                               archive=True),
    }
    if local_path:
        sources["local"] = DatasetSource("Thư mục ảnh local", Path(local_path).resolve(), "local")
    return sources


def valid_image_name(name):
    return not re.search(r'[<>:"/\\|?*\x00-\x1f]', name) and Path(name).suffix[1:].lower() in IMAGE_FORMATS


def inventory(source):
    """Return relative image paths and encoded sizes without loading any pixels."""
    result = []
    if source.archive:
        if source.path.is_file():
            with ZipFile(source.path) as archive:
                for entry in archive.infolist():
                    member = PurePosixPath(entry.filename)
                    if (member.parent.as_posix() == IMAGE_PREFIX.rstrip("/") and valid_image_name(member.name)
                            and not entry.is_dir()):
                        result.append((entry.filename, entry.file_size))
    elif source.path.is_dir():
        root = source.path.resolve()
        visited = set()
        pending = [root]
        while pending:
            parent = pending.pop()
            resolved = parent.resolve()
            if not resolved.is_relative_to(root) or resolved in visited:
                continue
            visited.add(resolved)
            with os.scandir(parent) as directory:
                for entry in directory:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    elif valid_image_name(entry.name) and entry.is_file(follow_symlinks=False):
                        result.append((Path(entry.path).relative_to(root).as_posix(),
                                       entry.stat(follow_symlinks=False).st_size))
    elif source.path.is_file() and valid_image_name(source.path.name):
        result.append((source.path.name, source.path.stat().st_size))
    return sorted(result, key=lambda entry: (entry[0].casefold(), entry[0]))


def select_entries(entries, limit, method, seed):
    if not 1 <= limit <= len(entries):
        raise ValueError("Số ảnh yêu cầu vượt quá số ảnh khả dụng.")
    if len({relative for relative, _ in entries}) != len(entries):
        raise ValueError("Nguồn ảnh có đường dẫn trùng nhau.")
    chosen = Random(seed).sample(entries, limit) if method == "random" else entries[:limit]
    stems = Counter(PurePosixPath(relative).stem.casefold() for relative, _ in chosen)
    used = {stem for stem, count in stems.items() if count == 1}
    selected = []
    for relative, size in chosen:
        path = PurePosixPath(relative)
        name = path.name
        if stems[path.stem.casefold()] > 1:
            suffix = sha256(relative.encode("utf-8")).hexdigest()[:12]
            stem = f"{path.stem[:160]}-{suffix}"
            while stem.casefold() in used:
                stem += "-"
            used.add(stem.casefold())
            name = f"{stem}{path.suffix}"
        selected.append({"source": relative, "name": name, "bytes": size})
    return selected


def source_image(path, relative):
    if path.is_file() and relative == path.name:
        return path
    return inside(path, relative)
