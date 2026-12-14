"""Read-only comparison of corrected annotations with verified BDD100K ground truth."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import PurePosixPath

from PIL import Image

from scripts.prepare_gt import convert_labels, iter_bdd_records
from src.batch_manager import read_state
from src.cvat_review import ReviewError, corrected_image_detections
from src.dashboard_runs import inside
from src.evaluation_io import Box, read_yolo_labels
from src.evaluation_metrics import AP_IOU, ERROR_TYPES, LOCALIZATION_MIN_IOU, analyze_errors, match_image


class GroundTruthUnavailable(ValueError):
    pass


@lru_cache(maxsize=16)
def label_batch(path, modified_ns, size, names):
    wanted = set(names)
    records = {}
    for record in iter_bdd_records(path):
        original = record["name"]
        if original in wanted:
            if original in records:
                records[original] = None
            else:
                records[original] = record.get("labels")
    return records


def original_names(files):
    try:
        selection = read_state(inside(files.root, "selection.json"))
    except FileNotFoundError:
        return {}
    return {entry["name"]: entry["source"] for entry in selection["images"]}


def dataset_location(project, record):
    source = record.get("source")
    split = "val" if source == "pilot" else source
    if split not in {"val", "train"}:
        raise GroundTruthUnavailable("Lượt chạy này không có ground truth BDD100K đã xác minh.")
    root = project / "data/raw/bdd100k"
    labels = inside(root, "labels", f"bdd100k_labels_images_{split}.json")
    if not labels.is_file():
        raise GroundTruthUnavailable("Thiếu tệp ground truth của tập BDD100K này.")
    return split, labels, inside(root, "images", "100k", split)


def verified_reference(files, source, image_root, name, relative):
    if source == "pilot":
        relative = PurePosixPath(relative).name
    try:
        reference = inside(image_root, relative)
        with reference.open("rb") as expected, files.image(name).open("rb") as snapshot:
            identical = file_digest(expected, "sha256").digest() == file_digest(snapshot, "sha256").digest()
        if not identical:
            raise GroundTruthUnavailable("Ảnh snapshot khác ảnh gốc BDD100K. Không thể dùng ground truth của ảnh gốc.")
    except FileNotFoundError:
        raise GroundTruthUnavailable("Thiếu ảnh gốc hoặc ảnh snapshot BDD100K để xác minh.") from None

    with Image.open(reference) as source_image:
        if source_image.getexif().get(274, 1) != 1:
            raise GroundTruthUnavailable("Ảnh gốc có hướng EXIF đặc biệt. Chưa xác minh được hệ tọa độ ground truth.")


def compare_corrected_with_gt(project, files, record, image_id, name, review):
    split, labels_path, image_root = dataset_location(project, record)
    originals = original_names(files)
    relative = originals.get(name, name)
    original = PurePosixPath(relative).name
    verified_reference(files, record.get("source"), image_root, name, relative)
    label_stat = labels_path.stat()
    start = image_id // 32 * 32
    batch_names = tuple(sorted({PurePosixPath(originals.get(item, item)).name for item in files.names[start:start + 32]}))
    labels = label_batch(labels_path, label_stat.st_mtime_ns, label_stat.st_size, batch_names).get(original)
    return compare_image(files, name, review, split, original, labels)


def compare_image(files, name, review, split, original, labels, *, include_issues=True):
    if not isinstance(labels, list):
        raise GroundTruthUnavailable("Không tìm thấy một bản ghi ground truth hợp lệ cho ảnh gốc BDD100K.")
    corrected = corrected_image_detections(files, name, review)
    if corrected["invalid_bbox_count"]:
        raise ReviewError("Ảnh có BBox sau hiệu chỉnh không hợp lệ. Xem Quality Check trước khi đối chiếu ground truth.")
    width, height = corrected["width"], corrected["height"]
    converted = convert_labels(original, labels, (width, height), files.mapper, Counter())
    ground_truth = [Box(class_id, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
                    for class_id, (cx, cy, w, h) in converted]
    predictions = [Box(box["project_id"], tuple(value / scale for value, scale in
                                               zip(box["bbox_xyxy"], (width, height, width, height), strict=True)))
                   for box in corrected["detections"]]
    matches = match_image(predictions, ground_truth, AP_IOU)
    diagnostics = analyze_errors(predictions, ground_truth, matches, AP_IOU)
    counts = Counter(item["type"] for item in diagnostics)
    summary = {"corrected_count": len(predictions), "ground_truth_count": len(ground_truth),
               "matched": len(matches.true_positives), "fp": len(matches.false_positives),
               "fn": len(matches.false_negatives), **{kind: counts[kind] for kind in ERROR_TYPES}}
    if not include_issues:
        try:
            prelabels = list(read_yolo_labels(files.label(name), set(files.classes)).values())
        except OSError:
            return summary, None, "Không đọc được tệp pre-label gốc của ảnh."
        except ValueError:
            return summary, None, "Tệp pre-label gốc của ảnh không hợp lệ."
        before = match_image(prelabels, ground_truth, AP_IOU)
        return summary, {"matched": len(before.true_positives), "fp": len(before.false_positives),
                         "fn": len(before.false_negatives)}, None

    def ground_truth_box(index):
        box = ground_truth[index - 1]
        return {"line": index, "class_name": files.classes[box.class_id],
                "bbox_xyxy": [max(0, min(value * scale, scale)) for value, scale in
                              zip(box.xyxy, (width, height, width, height), strict=True)]}

    issues = []
    for item in diagnostics:
        pred, gt = item["prediction_index"], item["ground_truth_index"]
        issues.append({"type": item["type"], "iou": item["iou"],
                       "corrected": corrected["detections"][pred - 1] if pred is not None else None,
                       "ground_truth": ground_truth_box(gt) if gt is not None else None})
    return {"available": True, "name": name, "width": width, "height": height, "source": "BDD100K",
            "split": split, "original_name": original, "match_iou": AP_IOU, "min_localization_iou": LOCALIZATION_MIN_IOU,
            "summary": summary,
            "issues": issues}


def compare_run_with_gt(project, files, record, review):
    split, labels_path, image_root = dataset_location(project, record)
    originals = original_names(files)
    by_original = defaultdict(list)
    for image_id, name in enumerate(files.names):
        relative = originals.get(name, name)
        by_original[PurePosixPath(relative).name].append((image_id, name, relative))

    if len(files.names) <= 32:
        stat = labels_path.stat()
        records = label_batch(labels_path, stat.st_mtime_ns, stat.st_size, tuple(sorted(by_original))).items()
    else:
        records = ((row["name"], row.get("labels")) for row in iter_bdd_records(labels_path)
                   if row["name"] in by_original)

    summaries, reasons, before_summaries, before_reasons, seen = {}, {}, {}, {}, set()
    for original, labels in records:
        duplicate = original in seen
        seen.add(original)
        for image_id, name, relative in by_original[original]:
            if duplicate:
                summaries.pop(image_id, None)
                before_summaries.pop(image_id, None)
                before_reasons.pop(image_id, None)
                reasons[image_id] = "Có nhiều bản ghi ground truth trùng tên ảnh gốc."
                continue
            try:
                verified_reference(files, record.get("source"), image_root, name, relative)
                summary, before, before_reason = compare_image(files, name, review, split, original, labels,
                                                               include_issues=False)
                summaries[image_id] = summary
                if before is not None:
                    before_summaries[image_id] = before
                else:
                    before_reasons[image_id] = before_reason
            except (GroundTruthUnavailable, ReviewError) as error:
                reasons[image_id] = str(error)
            except FileNotFoundError:
                reasons[image_id] = "Ảnh này chưa có bản ghi nhãn sau hiệu chỉnh."
            except (OSError, TypeError, ValueError, IndexError, SyntaxError, OverflowError, Image.DecompressionBombError):
                reasons[image_id] = "Không đọc được annotation hoặc ground truth của ảnh."

    rows = [{"image_id": image_id, "name": name, "summary": summaries.get(image_id),
             "before_summary": before_summaries.get(image_id), "before_reason": before_reasons.get(image_id),
             "reason": None if image_id in summaries else reasons.get(image_id, "Ảnh không có ground truth BDD100K.")}
            for image_id, name in enumerate(files.names)]
    keys = ("corrected_count", "ground_truth_count", "matched", "fp", "fn", *ERROR_TYPES)
    paired = {"images_compared": len(before_summaries), "before": None, "after": None}
    if before_summaries:
        for phase, scores in (("before", before_summaries), ("after", summaries)):
            paired[phase] = {key: sum(scores[image_id][key] for image_id in before_summaries)
                             for key in ("matched", "fp", "fn")}
    return {"available": True, "source": "BDD100K", "split": split, "match_iou": AP_IOU,
            "images_total": len(rows), "images_compared": len(summaries),
            "summary": {key: sum(row[key] for row in summaries.values()) for key in keys} if summaries else None,
            "paired": paired, "images": rows}
