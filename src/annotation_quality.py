"""Read-only structural checks of the stored CVAT annotation snapshot."""

from collections import Counter
from datetime import datetime, timezone

from PIL.Image import DecompressionBombError

from src.cvat_review import MAX_BOXES_PER_IMAGE, stored_box_errors


def issue(code, message, *, severity="error", box=None):
    return {"code": code, "severity": severity, "message": message, "box": box}


def valid_size(value):
    return type(value) is int and value > 0


def check_boxes(boxes, classes):
    issues = []
    if len(boxes) > MAX_BOXES_PER_IMAGE:
        issues.append(issue("box_limit", f"Ảnh vượt giới hạn {MAX_BOXES_PER_IMAGE} BBox."))
    seen = {}
    for index, box in enumerate(boxes, 1):
        errors = stored_box_errors(box, classes)
        if errors:
            issues.extend(issue(code, message, box=index) for code, message in errors)
            continue
        key = tuple(box)
        if key in seen:
            issues.append(issue("exact_duplicate", f"Trùng lớp và tọa độ với BBox #{seen[key]}.",
                                severity="warning", box=index))
        else:
            seen[key] = index
    return issues


def check_image(files, name, image_id, records):
    issues = []
    dimensions = None
    if image_id is None:
        issues.append(issue("unexpected_image", "Ảnh trong annotation không thuộc snapshot của lượt chạy."))
    else:
        try:
            dimensions = files.dimensions(name)
        except FileNotFoundError:
            issues.append(issue("missing_image", "Thiếu ảnh trong snapshot của lượt chạy."))
        except (OSError, ValueError, SyntaxError, IndexError, OverflowError, DecompressionBombError):
            issues.append(issue("unreadable_image", "Không đọc được kích thước ảnh trong snapshot."))

    if name not in records:
        issues.append(issue("missing_annotation", "Ảnh snapshot không có bản ghi annotation."))
        return None, issues
    record = records[name]
    if not isinstance(record, dict):
        issues.append(issue("image_record_format", "Bản ghi annotation của ảnh không hợp lệ."))
        return None, issues

    size = (record.get("width"), record.get("height"))
    if not all(map(valid_size, size)):
        issues.append(issue("invalid_image_size", "Kích thước ảnh trong annotation phải là số nguyên dương."))
    elif dimensions is not None and size != dimensions:
        issues.append(issue("image_size_mismatch", "Kích thước ảnh trong annotation không khớp snapshot."))

    boxes = record.get("boxes")
    if not isinstance(boxes, list):
        issues.append(issue("invalid_box_list", "Danh sách BBox của ảnh không hợp lệ."))
        return None, issues
    return len(boxes), issues + check_boxes(boxes, files.classes)


def check_corrected_annotations(files, review, *, read_error=False):
    """Return findings for the bytes read by the caller, without writing any artifacts."""
    run_issues = []
    records = review.get("images") if isinstance(review, dict) else None
    if read_error:
        run_issues.append(issue("unreadable_annotation", "Không đọc được tệp nhãn đã hiệu chỉnh."))
    elif not isinstance(records, dict):
        run_issues.append(issue("invalid_annotation", "Tệp nhãn đã hiệu chỉnh không có danh sách ảnh hợp lệ."))

    rows = []
    counts = Counter()
    severity = Counter()
    checked_boxes = None
    if isinstance(records, dict):
        snapshot = dict(zip(files.names, range(len(files.names))))
        checked_boxes = 0
        complete_box_count = True
        for name in dict.fromkeys([*snapshot, *records]):
            image_id = snapshot.get(name)
            count, findings = check_image(files, name, image_id, records)
            if count is None:
                complete_box_count = False
            else:
                checked_boxes += count
            state = result_status(findings)
            counts[state] += 1
            severity.update(finding["severity"] for finding in findings)
            rows.append({"image_id": image_id, "name": name, "status": state,
                         "bbox_checked": count, "issues": findings})

        if type(review.get("image_count")) is not int or review["image_count"] != len(records):
            run_issues.append(issue("image_count_mismatch", "Số ảnh lưu trong metadata không khớp với các bản ghi."))
        if complete_box_count and (type(review.get("bbox_count")) is not int or review["bbox_count"] != checked_boxes):
            run_issues.append(issue("box_count_mismatch", "Số BBox lưu trong metadata không khớp với các bản ghi."))
    severity.update(finding["severity"] for finding in run_issues)
    imported_at = review.get("imported_at") if isinstance(review, dict) else None
    return {
        "status": "FAIL" if severity["error"] else "WARNING" if severity["warning"] else "PASS",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "annotation_imported_at": imported_at if isinstance(imported_at, str) else None,
        "summary": {
            "images_checked": len(rows), "bbox_checked": checked_boxes,
            "images_passed": counts["PASS"], "images_with_warnings": counts["WARNING"],
            "images_failed": counts["FAIL"], "error_count": severity["error"], "warning_count": severity["warning"],
        },
        "run_issues": run_issues,
        "images": rows,
    }


def result_status(findings):
    if any(finding["severity"] == "error" for finding in findings):
        return "FAIL"
    return "WARNING" if findings else "PASS"
