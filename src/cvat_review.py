"""Validate CVAT corrections against the original dashboard run and compare both snapshots."""

from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
import json
from math import isfinite
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from defusedxml import ElementTree

from src.correction_analysis import EDIT_TYPES, compare_boxes, edit_rates
from src.dashboard_runs import inside
from src.evaluation_io import Box, read_yolo_labels


MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_BOXES_PER_IMAGE = 1000
MATCH_IOU = 0.5
TOLERANCE_PX = 1.0


class ReviewError(ValueError):
    pass


def image_name(value):
    return PurePosixPath(value.replace("\\", "/")).name


def verify_frames(frames, sizes):
    if len(frames) != len(sizes) or dict(frames) != sizes:
        raise ReviewError("Tên hoặc kích thước ảnh trong nhãn không khớp lượt chạy đã chọn.")


def append_box(boxes, class_id, coordinates, size):
    if class_id is None:
        raise ReviewError("Nhãn chứa lớp ngoài taxonomy của lượt chạy.")
    if len(boxes) >= MAX_BOXES_PER_IMAGE:
        raise ReviewError("Một ảnh có trên 1.000 bbox.")
    if len(coordinates) != 4 or not all(type(value) in (int, float) and isfinite(value) for value in coordinates):
        raise ReviewError("Tọa độ bbox CVAT không hợp lệ.")
    x1, y1, x2, y2 = coordinates
    width, height = size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ReviewError("Bbox CVAT nằm ngoài ảnh hoặc có kích thước không hợp lệ.")
    boxes.append(Box(class_id, (x1 / width, y1 / height, x2 / width, y2 / height)))


def read_uploaded_boxes(data, zipped, sizes, mapper, linked_task_id):
    if zipped:
        with ZipFile(BytesIO(data)) as archive:
            entries = [entry for entry in archive.infolist()
                       if not entry.is_dir() and image_name(entry.filename) == "annotations.xml"]
            if len(entries) != 1:
                raise ReviewError("ZIP phải chứa đúng một file annotations.xml.")
            if entries[0].file_size > MAX_UPLOAD_BYTES:
                raise ReviewError("annotations.xml trong ZIP vượt quá 16 MiB.")
            with archive.open(entries[0]) as xml:
                data = xml.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise ReviewError("annotations.xml trong ZIP vượt quá 16 MiB.")
    root = ElementTree.fromstring(data, forbid_dtd=True)
    if root.tag != "annotations" or root.findall("track"):
        raise ReviewError("Chọn file CVAT for images 1.1 chỉ chứa nhãn bbox.")
    task = root.findtext("meta/task/id")
    if task is not None:
        task = int(task)
        if task < 1:
            raise ReviewError("Task ID trong file CVAT không hợp lệ.")
        if linked_task_id is not None and task != linked_task_id:
            raise ReviewError("Task ID trong file CVAT không khớp lượt chạy đã chọn.")
    frames = [(image_name(frame.attrib["name"]), (int(frame.attrib["width"]), int(frame.attrib["height"])), frame)
              for frame in root.findall("image")]
    verify_frames([(name, size) for name, size, _ in frames], sizes)
    result = {}
    for name, size, frame in frames:
        boxes = result[name] = []
        for shape in frame:
            if shape.tag != "box" or float(shape.get("rotation", 0)) != 0:
                raise ReviewError("Lượt chạy này hỗ trợ bbox chữ nhật không xoay.")
            entry = mapper.map_bdd(shape.get("label")).entry
            append_box(boxes, entry.project_id if entry else None,
                       [float(shape.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr")], size)
    return result, task


def read_remote_boxes(client, task_id, sizes, classes):
    route = f"/api/tasks/{task_id}"
    meta = client.request("GET", route + "/data/meta")
    if meta["size"] != len(sizes) or meta.get("start_frame", 0) != 0 or meta.get("deleted_frames"):
        raise ReviewError("Danh sách frame CVAT không khớp snapshot của lượt chạy.")
    frames = [(image_name(frame["name"]), (frame["width"], frame["height"])) for frame in meta["frames"]]
    verify_frames(frames, sizes)
    class_ids = {name: project_id for project_id, name in classes.items()}
    labels = {label["id"]: class_ids.get(label["name"]) for label in
              client.items("/api/labels", {"task_id": task_id})}
    annotations = client.request("GET", route + "/annotations")
    if annotations.get("tags") or annotations.get("tracks"):
        raise ReviewError("Lượt chạy này hỗ trợ bbox chữ nhật không xoay.")
    result = {name: [] for name, _ in frames}
    for shape in annotations["shapes"]:
        frame = shape["frame"]
        if (shape["type"] != "rectangle" or shape.get("rotation", 0) != 0
                or type(frame) is not int or not 0 <= frame < len(frames)):
            raise ReviewError("CVAT trả về frame hoặc loại bbox không được hỗ trợ.")
        name, size = frames[frame]
        append_box(result[name], labels.get(shape["label_id"]), shape["points"], size)
    return result


def load_review(files):
    path = inside(files.root, "corrected_annotations.json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def save_review(files, review):
    target = inside(files.root, "corrected_annotations.json")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=files.root, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(review, handle, ensure_ascii=False, allow_nan=False)
            handle.close()
            temporary.replace(target)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)


def imported_review(method, task_id, sizes, boxes):
    return {"method": method, "task_id": task_id, "imported_at": datetime.now(timezone.utc).isoformat(),
            "image_count": len(sizes), "bbox_count": sum(map(len, boxes.values())), "evaluation": None,
            "images": {name: {"width": size[0], "height": size[1],
                              "boxes": [[box.class_id, *box.xyxy] for box in boxes[name]]}
                       for name, size in sizes.items()}}


def review_summary(review):
    if review is None:
        return None
    return {key: review[key] for key in ("method", "task_id", "imported_at", "image_count", "bbox_count", "evaluation")}


def stored_box_errors(box, classes):
    if not isinstance(box, list) or len(box) != 5:
        return [("box_format", "BBox phải gồm mã lớp và bốn tọa độ.")]
    class_id, *coordinates = box
    errors = []
    if type(class_id) is not int or class_id not in classes:
        errors.append(("unknown_class", "Mã lớp không thuộc taxonomy."))
    if not all(type(value) is int or type(value) is float and isfinite(value) for value in coordinates):
        return errors + [("invalid_coordinates", "Tọa độ phải là số hữu hạn.")]
    x1, y1, x2, y2 = coordinates
    if not (x1 < x2 and y1 < y2):
        errors.append(("invalid_box_size", "Chiều rộng và chiều cao phải dương."))
    if not all(0 <= coordinate <= 1 for coordinate in coordinates):
        errors.append(("box_outside_image", "Tọa độ chuẩn hóa nằm ngoài khoảng [0, 1]."))
    return errors


def corrected_image_detections(files, name, review):
    records = review.get("images") if isinstance(review, dict) else None
    if not isinstance(records, dict):
        raise ReviewError("Tệp nhãn đã hiệu chỉnh không có danh sách ảnh hợp lệ.")
    if name not in records:
        raise FileNotFoundError("Ảnh này không có bản ghi nhãn sau hiệu chỉnh.")
    record = records[name]
    if not isinstance(record, dict) or not isinstance(record.get("boxes"), list):
        raise ReviewError("Bản ghi BBox sau hiệu chỉnh của ảnh không hợp lệ.")

    try:
        width, height = files.dimensions(name)
    except FileNotFoundError:
        raise ReviewError("Thiếu ảnh snapshot để hiển thị nhãn sau hiệu chỉnh.") from None
    stored_size = record.get("width"), record.get("height")
    if any(type(value) is not int for value in stored_size) or stored_size != (width, height):
        raise ReviewError("Kích thước ảnh trong nhãn sau hiệu chỉnh không khớp snapshot.")

    detections = []
    for line, box in enumerate(record["boxes"], 1):
        if stored_box_errors(box, files.classes):
            continue
        class_id, x1, y1, x2, y2 = box
        detections.append({"line": line, "project_id": class_id, "class_name": files.classes[class_id],
                           "bbox_xyxy": [x1 * width, y1 * height, x2 * width, y2 * height]})
    return {"name": name, "width": width, "height": height, "detections": detections,
            "invalid_bbox_count": len(record["boxes"]) - len(detections)}


def evaluate_review(files, review):
    counts = Counter(dict.fromkeys((*EDIT_TYPES, "initial_boxes", "final_boxes"), 0))
    for name in files.names:
        image = review["images"][name]
        initial = list(read_yolo_labels(files.label(name), set(files.classes)).values())
        final = [Box(class_id, tuple(coords)) for class_id, *coords in image["boxes"]]
        result, _ = compare_boxes(initial, final, (image["width"], image["height"]), MATCH_IOU, TOLERANCE_PX)
        counts.update(result)
    return {**counts, **edit_rates(counts), "match_iou": MATCH_IOU, "tolerance_px": TOLERANCE_PX}
