"""Shared Ultralytics YOLO archive layout for CVAT imports."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import yaml


IMAGE_PREFIX = "images/val/"
LABEL_PREFIX = "labels/val/"


def write_image_archive(path, source, names):
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(source / name, IMAGE_PREFIX + name)


def write_yolo_archive(path, source, names, labels, mapper):
    config = {"path": "./", "val": "val.txt", "names": {row.project_id: row.bdd_name for row in mapper.classes}}
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("data.yaml", yaml.safe_dump(config, sort_keys=False))
        archive.writestr("val.txt", "\n".join(IMAGE_PREFIX + name for name in names) + "\n")
        for name in names:
            archive.write(source / name, IMAGE_PREFIX + name)
            archive.writestr(LABEL_PREFIX + Path(name).stem + ".txt", labels(name))
