"""Store per-image Visual QA decisions separately from annotation snapshots."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from typing import Literal

from src.annotation_quality import check_image, result_status
from src.batch_manager import read_state
from src.cvat_review import ReviewError


ApprovalStatus = Literal["pending", "approved", "needs_revision", "rejected"]
APPROVAL_STATUSES = ("pending", "approved", "needs_revision", "rejected")


def read_decisions(files):
    path = files.root / "visual_qa_decisions.json"
    if path.is_symlink():
        raise ReviewError("Đường dẫn tệp kiểm duyệt không hợp lệ.")
    try:
        decisions = read_state(path)
    except FileNotFoundError:
        decisions = {}
    return path, decisions


def review_images(review):
    images = review.get("images") if isinstance(review, dict) else None
    if not isinstance(images, dict):
        raise ReviewError("Tệp nhãn đã hiệu chỉnh không có danh sách ảnh hợp lệ.")
    return images


def image_annotation_version(files, review, images, name):
    return sha256(json.dumps(
        [files.root.name, name, review.get("imported_at"), review.get("task_id"), name in images, images.get(name)],
        sort_keys=True, separators=(",", ":"),
    ).encode("ascii")).hexdigest()


def approval_state(files, review, image_id, name):
    images = review_images(review)
    _, findings = check_image(files, name, image_id, images)
    quality = result_status(findings)
    annotation_version = image_annotation_version(files, review, images, name)
    path, decisions = read_decisions(files)
    previous = decisions.get(name)
    return path, decisions, annotation_version, approval_result(image_id, quality, findings, annotation_version, previous)


def effective_status(record, annotation_version, quality):
    if record is None or record["annotation_version"] != annotation_version:
        return "pending"
    if record["status"] == "approved" and quality == "FAIL":
        return "pending"
    return record["status"]


def approval_progress(files, review, decisions, *, status, query, offset, limit):
    images = review_images(review) if review is not None else None
    query = query.strip().casefold()
    totals = dict.fromkeys(APPROVAL_STATUSES, 0)
    matches = 0
    page = []
    for image_id, name in enumerate(files.names):
        state = "pending"
        record = decisions.get(name) if images is not None else None
        if record is not None:
            version = image_annotation_version(files, review, images, name)
            state = effective_status(record, version, None)
            if state == "approved":
                _, findings = check_image(files, name, image_id, images)
                state = effective_status(record, version, result_status(findings))
        totals[state] += 1
        if (status is not None and state != status) or query not in name.casefold():
            continue
        if offset <= matches < offset + limit:
            page.append({"id": image_id, "name": name, "status": state})
        matches += 1
    return {"images": page, "count": matches, "offset": offset, "page_size": limit,
            "total": len(files.names), "summary": totals, "annotation_available": images is not None}


def approval_result(image_id, quality, findings, annotation_version, record):
    decision = None
    record_id = ""
    if record is not None:
        record_id = record["id"]
        decision = {key: record[key] for key in ("status", "note", "decided_at")}
        decision["is_current"] = effective_status(record, annotation_version, quality) != "pending"
    version = sha256((annotation_version + record_id).encode("ascii")).hexdigest()
    return {"image_id": image_id, "quality_status": quality, "issues": findings,
            "can_approve": quality != "FAIL", "decision": decision, "version": version}


def save_approval(path, decisions, name, annotation_version, status, note):
    record = {"id": uuid4().hex, "annotation_version": annotation_version,
              "status": status, "note": note.strip(), "decided_at": datetime.now(timezone.utc).isoformat()}
    decisions[name] = record
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(decisions, handle, ensure_ascii=True, allow_nan=False)
            handle.close()
            temporary.replace(path)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)
    return record
