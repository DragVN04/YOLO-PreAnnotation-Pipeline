"""Serve the local dashboard and run the existing YOLO pipeline in a worker."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import json
import logging
from mimetypes import guess_type
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Lock
from time import monotonic
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

from defusedxml.common import DefusedXmlException
from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL.Image import DecompressionBombError
from ijson import JSONError
import requests
from starlette.concurrency import run_in_threadpool

from scripts.inference import PROJECT_ROOT, select_images
from src.annotation_quality import check_corrected_annotations
from src.batch_manager import MIB, initial_progress, load_processing, read_state, run_batches, write_state
from src.corrected_ground_truth import GroundTruthUnavailable, compare_corrected_with_gt, compare_run_with_gt
from src.cvat_archives import IMAGE_PREFIX
from src.cvat_publish import CVATClient, CVATError
from src.cvat_review import (MAX_UPLOAD_BYTES, ReviewError, corrected_image_detections, evaluate_review, imported_review, load_review,
                             read_remote_boxes, read_uploaded_boxes, review_summary, save_review)
from src.dashboard_reports import Reports, taxonomy
from src.dashboard_runs import IMAGE_FORMATS, TIFF_FORMATS, RunFiles, inside, tiff_preview
from src.dataset_selector import available_sources, inventory, select_entries
from src.taxonomy_mapper import TaxonomyMapper
from src.visual_qa import ApprovalStatus, approval_progress, approval_result, approval_state, read_decisions, save_approval


WEB_ROOT = PROJECT_ROOT / "dashboard"
CVAT_ENV_FILE = PROJECT_ROOT / ".env"
BENCHMARK = PROJECT_ROOT / "outputs/calibration_validation/baseline_vs_calibrated.csv"
WEIGHTS = PROJECT_ROOT / "yolo26n.pt"
CONFIDENCE_CONFIG = PROJECT_ROOT / "configs/calibrated_inference.yaml"
CVAT_BUSY = {"queued", "uploading", "importing"}
CVAT_RETRY_ERROR = "Không hoàn tất được kết nối CVAT. Kiểm tra kết nối rồi thử lại."
CVAT_SAFE_ERRORS = {
    "Cần cấu hình CVAT_ACCESS_TOKEN trước khi gửi.",
    "Cấu hình đích CVAT đã thay đổi. Dùng lại cấu hình của lần gửi này.",
    "Có nhiều task CVAT cùng tên lần chạy. Hãy kiểm tra trên CVAT.",
    "Project CVAT cần có đủ 8 lớp trong taxonomy và hỗ trợ bounding box.",
    "CVAT vẫn đang xử lý. Bấm thử lại để tiếp tục theo dõi yêu cầu đã gửi.",
    "CVAT không xử lý được ảnh của lô này. Xem mục Requests trong CVAT.",
    "Số ảnh trong task CVAT khác số ảnh đã pre-label.",
    "CVAT không nhập được nhãn. Xem mục Requests trong CVAT rồi thử lại.",
    "Thiếu ảnh hoặc nhãn của lần chạy. Kiểm tra snapshot trước khi gửi.",
    "CVAT trả về ID task không hợp lệ.",
    "Lượt chạy vượt giới hạn ảnh cho một task CVAT. Hãy tải các gói chia theo phần.",
}
RUN_ARTIFACT_ERROR = "Artifact inference bị thiếu hoặc không hợp lệ. Kiểm tra snapshot ảnh, nhãn và predictions.csv."
REPORT_ARTIFACT_ERROR = "Báo cáo đã lưu thiếu dữ liệu hoặc sai định dạng. Kiểm tra artifact của nguồn này."
ARTIFACT_ERRORS = (OSError, ValueError, TypeError, KeyError, csv.Error, DecompressionBombError)
LOGGER = logging.getLogger(__name__)


class RunInput(BaseModel):
    source: str
    name: str = Field(default="", max_length=80)
    image_limit: int | None = Field(default=None, ge=1, strict=True)
    send_to_cvat: bool = False
    scope: Literal["partial", "all"] = "partial"
    confirm_large: bool = False
    sampling: Literal["first", "random"] = "first"
    seed: int | None = Field(default=None, ge=0, le=4294967295, strict=True)
    confidence_profile: Literal["per_class", "global", "baseline", "custom"] = "per_class"
    confidence: float | None = Field(default=None, gt=0, le=1, strict=True)
    chunk_size: int | None = Field(default=None, ge=1, strict=True)
    batch_size: int | None = Field(default=None, ge=1, strict=True)
    imgsz: int | None = Field(default=None, ge=1, strict=True)
    device: Literal["auto", "cpu"] | None = None


class ImageApprovalInput(BaseModel):
    status: Literal["approved", "needs_revision", "rejected"]
    note: str = Field(default="", max_length=2000)
    version: str = Field(pattern=r"^[a-f0-9]{64}$")


class Dashboard:
    def __init__(self, root, client, sources):
        self.root = root
        self.client = client
        self.sources = sources
        self.mapper = TaxonomyMapper()
        self.reports = Reports(PROJECT_ROOT / "outputs")
        self.processing = load_processing(PROJECT_ROOT)
        self.device = os.environ.get("DASHBOARD_DEVICE", self.processing.device)
        self.weights = inside(PROJECT_ROOT, self.processing.weights)
        self.profile_choices = self.processing.profiles(PROJECT_ROOT, self.mapper)
        if self.device not in {"auto", "cpu"}:
            raise ValueError("DASHBOARD_DEVICE phải là auto hoặc cpu.")
        self.lock = Lock()
        self.review_lock = Lock()
        self.stop = Event()
        self.sources_counted_at = None
        self.source_metadata = []
        self.executor = ThreadPoolExecutor(max_workers=1)

    def directory(self, run_id):
        return inside(self.root, run_id)

    def read(self, run_id):
        with inside(self.directory(run_id), "run.json").open(encoding="utf-8") as file:
            record = json.load(file)
        if (not isinstance(record, dict) or record.get("id") != run_id
                or record.get("status") not in {"queued", "running", "done", "partial", "failed"}
                or not isinstance(record.get("created_at"), str) or not isinstance(record.get("name"), str)
                or not isinstance(record.get("cvat_status"), str)):
            raise ValueError("Invalid run record")
        return record

    def write(self, record):
        path = inside(self.directory(record["id"]), "run.json")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    def update(self, run_id, **fields):
        with self.lock:
            record = self.read(run_id)
            record.update(fields)
            self.write(record)

    def records(self):
        records = []
        with self.lock:
            for path in self.root.glob("*/run.json"):
                run_id = path.parent.name
                if re.fullmatch(r"[0-9a-f]{32}", run_id):
                    try:
                        record = self.read(run_id)
                        if record["status"] in {"queued", "running"}:
                            path = inside(self.directory(run_id), "progress.json")
                            if path.is_file():
                                record["progress"] = read_state(path)
                        records.append(record)
                    except ARTIFACT_ERRORS:
                        LOGGER.warning("Ignoring unreadable run %s", run_id)
        return sorted(records, key=lambda record: record["created_at"], reverse=True)

    def restore(self):
        for record in reversed(self.records()):
            run_id = record["id"]
            if record["status"] in {"queued", "running"}:
                self.executor.submit(self.prelabel, run_id)
            elif record["status"] in {"done", "partial"} and record["cvat_status"] in CVAT_BUSY:
                self.executor.submit(self.publish, run_id)

    def describe_sources(self):
        now = monotonic()
        if self.sources_counted_at is None or now - self.sources_counted_at > 10:
            sources = []
            for key, source in self.sources.items():
                try:
                    entries = inventory(source)
                except (OSError, ValueError, BadZipFile):
                    continue
                if entries:
                    metadata = source.metadata(key, len(entries))
                    if key == "pilot" and metadata["ground_truth_available"]:
                        try:
                            gt_names = {row["image"] for row in read_state(source.ground_truth)["images"]}
                            metadata["ground_truth_available"] = all(
                                PurePosixPath(relative).name in gt_names for relative, _ in entries)
                        except ARTIFACT_ERRORS:
                            metadata["ground_truth_available"] = False
                    sources.append(metadata)
            self.source_metadata = sources
            self.sources_counted_at = monotonic()
        return self.source_metadata

    def create(self, payload):
        source = self.sources.get(payload.source)
        if source is None:
            raise HTTPException(400, "Nguồn ảnh đã chọn không khả dụng.")
        try:
            entries = inventory(source)
        except (OSError, ValueError, BadZipFile):
            raise HTTPException(400, "Không đọc được nguồn ảnh đã chọn.") from None
        available = len(entries)
        if not available:
            raise HTTPException(400, "Nguồn đã chọn không có ảnh khả dụng.")
        options = self.processing
        limit = available if payload.scope == "all" else (
            payload.image_limit or min(available, options.default_image_limit))
        if limit > available:
            raise HTTPException(422, f"Nguồn đã chọn có {available} ảnh.")
        if limit >= options.large_run_confirmation and not payload.confirm_large:
            raise HTTPException(409, f"Xác nhận trước khi xử lý {limit} ảnh.")
        if payload.send_to_cvat and not self.client.configured:
            raise HTTPException(409, "Cần cấu hình CVAT_ACCESS_TOKEN trước khi tự động gửi.")
        if payload.send_to_cvat and limit > options.cvat_task_image_limit:
            raise HTTPException(409, "Lượt lớn cần chia gói offline trước khi nhập CVAT.")
        chunk_size = payload.chunk_size or options.default_chunk_size
        batch_size = payload.batch_size or options.default_batch_size
        imgsz = payload.imgsz or options.default_imgsz
        if chunk_size > options.max_chunk_size or batch_size not in options.batch_sizes or imgsz not in options.image_sizes:
            raise HTTPException(422, "Kích thước lô, kích thước ảnh hoặc số ảnh mỗi đợt GPU không hợp lệ.")
        profile = self.profile_choices.get(payload.confidence_profile)
        if profile is None or (payload.confidence_profile == "custom") != (payload.confidence is not None):
            raise HTTPException(422, "Cấu hình độ tin cậy không khả dụng hoặc thiếu ngưỡng tùy chọn.")
        confidence = profile["policy"] or {"mode": "global", "global_threshold": payload.confidence}
        seed = (payload.seed if payload.seed is not None else options.random_seed) if payload.sampling == "random" else None
        try:
            selected = select_entries(entries, limit, payload.sampling, seed)
            if shutil.disk_usage(self.root).free < options.min_free_disk_mib * MIB + sum(row["bytes"] for row in selected):
                raise HTTPException(409, "Không đủ dung lượng để lưu ảnh và kết quả của lượt này.")
        except ValueError as error:
            raise HTTPException(422, str(error)) from None

        run_id = uuid4().hex
        directory = self.directory(run_id)
        directory.mkdir(parents=True)
        processing = {"scope": payload.scope, "sampling": payload.sampling, "seed": seed, "chunk_size": chunk_size,
                      "batch_size": batch_size, "imgsz": imgsz, "device": payload.device or self.device,
                      "weights_name": self.weights.name,
                      "confidence_profile": payload.confidence_profile, "confidence_label": profile["label"],
                      "confidence": confidence, "dataset_split": source.split}
        write_state(directory / "selection.json", {"source_path": str(source.path.resolve()), "archive": source.archive,
                                                  "available": available, "weights": str(self.weights),
                                                  "processing": processing, "images": selected})
        name = payload.name.strip() or source.label
        record = {"id": run_id, "name": name, "source": payload.source,
                  "source_label": source.label, "image_limit": limit, "processing": processing,
                  "progress": initial_progress(limit),
                  "created_at": datetime.now(timezone.utc).isoformat(), "status": "queued",
                  "send_to_cvat": payload.send_to_cvat, "cvat_status": "idle", "requested_device": self.device}
        if payload.send_to_cvat:
            record["cvat_destination"] = self.destination()
        with self.lock:
            self.write(record)
        self.executor.submit(self.prelabel, run_id)
        return public_record(record)

    def snapshot(self, record, run_dir):
        path = self.sources[record["source"]].path
        batch = inside(run_dir, "images")
        if batch.is_dir():
            return batch
        stage = inside(run_dir, f"images-staging-{uuid4().hex}")
        stage.mkdir()
        limit = record["image_limit"]
        try:
            if record["source"] == "pilot":
                with ZipFile(path) as archive:
                    members = sorted(member for member in archive.namelist()
                                     if PurePosixPath(member).parent.as_posix() == IMAGE_PREFIX.rstrip("/")
                                     and PurePosixPath(member).suffix[1:].lower() in IMAGE_FORMATS)
                    for member in members[:limit]:
                        name = PurePosixPath(member).name
                        if re.search(r"[\\:\r\n]", name):
                            raise ValueError("Invalid image name in pilot archive")
                        with archive.open(member) as image, inside(stage, name).open("xb") as target:
                            shutil.copyfileobj(image, target)
            else:
                images, _ = select_images(path, IMAGE_FORMATS, limit)
                for image in images:
                    if re.search(r"[\\:\r\n]", image.name):
                        raise ValueError("Invalid image name in source directory")
                    shutil.copyfile(inside(path if path.is_dir() else path.parent, image.name), stage / image.name)
            stage.replace(batch)
        finally:
            if stage.is_dir():
                shutil.rmtree(stage)
        return batch

    def prelabel(self, run_id):
        try:
            run_dir = self.directory(run_id)
            self.update(run_id, status="running")
            with self.lock:
                record = self.read(run_id)
            selection = inside(run_dir, "selection.json")
            if selection.is_file():
                with inside(run_dir, "inference.log").open("a", encoding="utf-8") as log:
                    result = run_batches(run_dir, read_state(selection), self.mapper, self.processing, self.stop,
                                         lambda progress: write_state(inside(run_dir, "progress.json"), progress), log)
                if result is None:
                    return
                auto_send = result["status"] == "done" and record["send_to_cvat"]
                self.update(run_id, **result, cvat_status="queued" if auto_send else "idle")
                if auto_send:
                    self.publish(run_id)
                return
            output = inside(run_dir, "prelabels")
            if not output.is_dir():
                batch = self.snapshot(record, run_dir)
                command = [sys.executable, "-m", "scripts.inference", "--source", str(batch),
                           "--weights", str(WEIGHTS), "--output-dir", str(output),
                           "--imgsz", str(self.processing.default_imgsz), "--batch", str(self.processing.default_batch_size),
                           "--device", record.get("requested_device") if record.get("requested_device") in {"auto", "cpu"}
                           else self.device, "--all-images",
                           "--confidence-config", str(CONFIDENCE_CONFIG)]
                worker_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
                worker_env.pop("CVAT_ACCESS_TOKEN", None)
                with inside(run_dir, "inference.log").open("wb") as log:
                    subprocess.run(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   env=worker_env, check=True)
            summary = json.loads(inside(output, "inference_summary.json").read_text(encoding="utf-8"))
            self.update(run_id, status="done", summary=summary,
                        cvat_status="queued" if record["send_to_cvat"] else "idle")
        except subprocess.CalledProcessError:
            log = inside(run_dir, "inference.log").read_text(encoding="utf-8", errors="replace").casefold()
            error = ("GPU hết VRAM. Giảm số ảnh mỗi lần chạy hoặc khởi động dashboard ở chế độ CPU."
                     if "out of memory" in log else "Inference thất bại. Mở nhật ký để xem chi tiết.")
            self.update(run_id, status="failed", error=error)
            return
        except Exception:
            LOGGER.exception("Cannot complete run %s", run_id)
            self.update(run_id, status="failed", error="Không chuẩn bị được ảnh hoặc đọc output inference.")
            return
        if record["send_to_cvat"]:
            self.publish(run_id)

    def destination(self):
        return {"host": self.client.host, "org": self.client.org, "project_id": self.client.project_id}

    def publish(self, run_id):
        try:
            with self.lock:
                record = self.read(run_id)
            if not self.client.configured:
                raise CVATError("Cần cấu hình CVAT_ACCESS_TOKEN trước khi gửi.")
            if record["cvat_destination"] != self.destination():
                raise CVATError("Cấu hình đích CVAT đã thay đổi. Dùng lại cấu hình của lần gửi này.")
            run_dir = self.directory(run_id)
            files = RunFiles(run_dir, self.mapper)
            if len(files.names) > self.processing.cvat_task_image_limit:
                raise CVATError("Lượt chạy vượt giới hạn ảnh cho một task CVAT. Hãy tải các gói chia theo phần.")
            for name in files.names:
                if not files.image(name).is_file() or not files.label(name).is_file():
                    raise CVATError("Thiếu ảnh hoặc nhãn của lần chạy. Kiểm tra snapshot trước khi gửi.")
            self.client.publish(record, run_dir, lambda **fields: self.update(run_id, **fields))
        except CVATError as error:
            self.update(run_id, cvat_status="failed", cvat_error=str(error))
        except Exception:
            LOGGER.exception("Cannot publish run %s", run_id)
            self.update(run_id, cvat_status="failed", cvat_error=CVAT_RETRY_ERROR)

    def queue_publish(self, run_id):
        with self.lock:
            record = self.read(run_id)
            if record["status"] not in {"done", "partial"}:
                raise HTTPException(409, "Cần hoàn tất pre-label trước khi gửi.")
            if record["cvat_status"] in CVAT_BUSY | {"ready"}:
                return public_record(record)
            if not self.client.configured:
                raise HTTPException(409, "Cần cấu hình CVAT_ACCESS_TOKEN trước khi gửi.")
            files = RunFiles(self.directory(run_id), self.mapper)
            if len(files.names) > self.processing.cvat_task_image_limit:
                raise HTTPException(409, "Lượt chạy vượt giới hạn ảnh cho một task CVAT. Hãy tải các gói chia theo phần.")
            record.setdefault("cvat_destination", self.destination())
            record.update(cvat_status="queued", cvat_error=None)
            self.write(record)
        self.executor.submit(self.publish, run_id)
        return public_record(record)


def cvat_url(record):
    destination = record.get("cvat_destination")
    url = record.get("cvat_url")
    if record["cvat_status"] != "ready" or not isinstance(destination, dict) or not isinstance(url, str):
        return None
    try:
        host = destination["host"]
        parsed = urlsplit(host)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (parsed.hostname and not parsed.username and not parsed.password and not parsed.path
                and not parsed.query and not parsed.fragment
                and (parsed.scheme == "https" or local and parsed.scheme == "http")
                and not re.search(r"[\\\s]", url)
                and re.fullmatch(re.escape(host) + r"/tasks/[1-9]\d*(?:/jobs/[1-9]\d*)?", url)):
            return url
    except (KeyError, ValueError, TypeError):
        pass
    return None


def public_record(record):
    fields = ("id", "name", "source_label", "created_at", "status", "image_limit", "cvat_status", "processing", "progress")
    result = {key: record[key] for key in fields if key in record}
    if record.get("error"):
        result["error"] = next((message for message in (
            "GPU hết VRAM. Giảm số ảnh mỗi lần chạy hoặc khởi động dashboard ở chế độ CPU.",
            "Không chuẩn bị được ảnh hoặc đọc output inference.",
            "GPU hết VRAM. Thử giảm số ảnh mỗi đợt GPU hoặc dùng CPU.",
            "Lượt chạy dừng tại một lô lỗi. Xem nhật ký để biết chi tiết.",
            "Lượt chạy không có ảnh xử lý thành công. Xem nhật ký để biết chi tiết.",
        ) if record["error"] == message), "Inference thất bại. Mở nhật ký nếu có để xem chi tiết.")
    if record.get("cvat_error"):
        error = record["cvat_error"]
        match = re.fullmatch(r"CVAT trả về HTTP ([3-5]\d\d)(?: khi gọi /api/[^\r\n]+)?\.", str(error))
        result["cvat_error"] = f"CVAT trả về HTTP {match[1]}. Kiểm tra cấu hình và Requests trong CVAT." if match else (
            error if error in CVAT_SAFE_ERRORS else CVAT_RETRY_ERROR)
    if url := cvat_url(record):
        result["cvat_url"] = url
    summary = record.get("summary")
    if isinstance(summary, dict):
        result["summary"] = {key: summary.get(key) for key in (
            "images_processed", "images_without_predictions", "total_predictions", "wall_time_seconds", "device",
            "imgsz", "batch", "confidence_threshold")}
        result["summary"]["classes"] = [{key: row.get(key) for key in ("project_id", "bdd_name", "predictions")}
                                        for row in summary.get("classes", []) if isinstance(row, dict)]
    return result


def configured_cvat_client():
    file_values = dotenv_values(CVAT_ENV_FILE, interpolate=False, encoding="utf-8-sig")

    def setting(key, default=""):
        return (os.environ.get(key, file_values.get(key, default)) or "").strip()

    project = setting("CVAT_PROJECT_ID")
    if project and not re.fullmatch(r"[1-9][0-9]*", project):
        raise ValueError("CVAT_PROJECT_ID phải là số nguyên dương.")
    token = setting("CVAT_ACCESS_TOKEN", file_values.get("CVAT_TOKEN"))
    return CVATClient(setting("CVAT_SERVER_URL") or "https://app.cvat.ai", token,
                      int(project) if project else None, setting("CVAT_ORG"))


@asynccontextmanager
async def lifespan(app):
    root = Path(os.environ.get("DASHBOARD_RUNS_DIR", PROJECT_ROOT / "outputs/dashboard")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    client = configured_cvat_client()
    sources = available_sources(PROJECT_ROOT, os.environ.get("DASHBOARD_IMAGES_DIR"))
    dashboard = app.state.dashboard = Dashboard(root, client, sources)
    dashboard.restore()
    try:
        yield
    finally:
        dashboard.stop.set()
        dashboard.executor.shutdown(wait=True, cancel_futures=True)
        client.session.close()


app = FastAPI(title="YOLO Pipeline Dashboard", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/api/config")
def config(request: Request):
    dashboard = request.app.state.dashboard
    settings = dashboard.processing
    profiles = dashboard.profile_choices
    return {"sources": dashboard.describe_sources(),
            "cvat_configured": dashboard.client.configured, "class_count": len(dashboard.mapper.classes),
            "dataset": dashboard.mapper.metadata["source_dataset"],
            "processing": {**settings.model_dump(exclude={"weights", "per_class_profile", "global_profile"}),
                           "profiles": [{"id": key, **value} for key, value in profiles.items()]},
            "model": {"family": dashboard.mapper.metadata["model_family"], "weights": dashboard.weights.name,
                      "weights_present": dashboard.weights.is_file(),
                      "confidence": profiles.get("per_class", {}).get("policy"),
                      "confidence_config": settings.per_class_profile,
                      "imgsz": settings.default_imgsz, "batch": settings.default_batch_size, "device": dashboard.device}}


@app.get("/api/benchmark")
def benchmark():
    if not BENCHMARK.is_file():
        return []
    try:
        with BENCHMARK.open(encoding="utf-8-sig", newline="") as file:
            keys = ("configuration", "total_images", "precision", "recall", "f1", "cost_reduction_pct")
            return [{key: row[key] for key in keys} for row in csv.DictReader(file, strict=True)]
    except ARTIFACT_ERRORS:
        raise HTTPException(422, REPORT_ARTIFACT_ERROR) from None


@app.get("/api/runs")
def runs(request: Request):
    return [public_record(record) for record in request.app.state.dashboard.records()]


def check_origin(request):
    origin = request.headers.get("origin")
    if origin is not None and origin != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Yêu cầu phải xuất phát từ dashboard local.")


@app.post("/api/runs", status_code=202)
def create_run(payload: RunInput, request: Request):
    check_origin(request)
    return request.app.state.dashboard.create(payload)


@app.post("/api/runs/{run_id}/cvat", status_code=202)
def send_to_cvat(run_id: UUID, request: Request):
    check_origin(request)
    try:
        return request.app.state.dashboard.queue_publish(run_id.hex)
    except FileNotFoundError:
        raise HTTPException(404, "Không tìm thấy lần chạy.") from None
    except ARTIFACT_ERRORS:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None


@app.get("/api/runs/{run_id}/log")
def inference_log(run_id: UUID, request: Request):
    dashboard = request.app.state.dashboard
    try:
        path = inside(dashboard.directory(run_id.hex), "inference.log")
        log = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        raise HTTPException(404, "Chưa có nhật ký inference.") from None
    log = dashboard.client.redact(log)
    log = re.sub(r"(?i)(?:[a-z]:[\\/]|\\\\)[^\r\n\"'<>]+|(?<![\w:/])/(?:[^\s/]+/)+[^\s]+", "[đường dẫn cục bộ]", log)
    return PlainTextResponse(log, headers={"X-Content-Type-Options": "nosniff"})


def completed_record(request, run_id):
    dashboard = request.app.state.dashboard
    try:
        record = dashboard.read(run_id.hex)
    except FileNotFoundError:
        raise HTTPException(404, "Không tìm thấy lần chạy.") from None
    except ARTIFACT_ERRORS:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None
    if record["status"] not in {"done", "partial"}:
        raise HTTPException(409, "Kết quả có sau khi inference hoàn tất.")
    return record


def completed_files(request, run_id):
    completed_record(request, run_id)
    return run_files(request.app.state.dashboard, run_id)


def run_files(dashboard, run_id):
    try:
        return RunFiles(dashboard.directory(run_id.hex), dashboard.mapper)
    except ARTIFACT_ERRORS:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None


def review_context(request, run_id):
    dashboard = request.app.state.dashboard
    record = completed_record(request, run_id)
    files = run_files(dashboard, run_id)
    task_id = record.get("cvat_task_id")
    task_id = task_id if type(task_id) is int and task_id > 0 else None
    return dashboard, record, files, task_id


@app.get("/api/runs/{run_id}/review")
def corrected_review(run_id: UUID, request: Request):
    dashboard, record, files, task_id = review_context(request, run_id)
    try:
        with dashboard.review_lock:
            review = review_summary(load_review(files))
    except ARTIFACT_ERRORS:
        raise HTTPException(422, "Không đọc được nhãn đã hiệu chỉnh của lượt chạy.") from None
    return {"task_id": task_id, "image_count": len(files.names), "annotation": review,
            "can_fetch": bool(task_id and dashboard.client.configured and record["cvat_status"] == "ready"
                              and record.get("cvat_destination") == dashboard.destination())}


@app.get("/api/runs/{run_id}/review/quality")
def corrected_annotation_quality(run_id: UUID, request: Request):
    dashboard, _, files, _ = review_context(request, run_id)
    try:
        with dashboard.review_lock:
            with inside(files.root, "corrected_annotations.json").open(encoding="utf-8") as source:
                review = json.load(source)
    except FileNotFoundError:
        raise HTTPException(404, "Lượt chạy này chưa có nhãn đã hiệu chỉnh.") from None
    except (OSError, ValueError, RecursionError):
        return check_corrected_annotations(files, None, read_error=True)
    return check_corrected_annotations(files, review)


def store_cvat_review(dashboard, files, method, task_id, sizes, boxes):
    review = imported_review(method, task_id, sizes, boxes)
    with dashboard.review_lock:
        save_review(files, review)
    return review_summary(review)


def import_review_upload(request, run_id, data, zipped):
    dashboard, _, files, task_id = review_context(request, run_id)
    try:
        sizes = {name: files.dimensions(name) for name in files.names}
        boxes, exported_task = read_uploaded_boxes(data, zipped, sizes, files.mapper, task_id)
        return store_cvat_review(dashboard, files, "upload", exported_task or task_id, sizes, boxes)
    except ReviewError as error:
        raise HTTPException(422, str(error)) from None
    except (*ARTIFACT_ERRORS, ParseError, BadZipFile, DefusedXmlException, RuntimeError, OverflowError):
        raise HTTPException(422, "Không đọc được file XML/ZIP hoặc ảnh gốc của lượt chạy.") from None


@app.post("/api/runs/{run_id}/review/upload")
async def upload_corrected_review(run_id: UUID, request: Request):
    check_origin(request)
    media_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
    if media_type not in {"application/xml", "text/xml", "application/zip"}:
        raise HTTPException(415, "Chọn file XML hoặc ZIP xuất từ CVAT.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File annotation vượt quá 16 MiB.")
        data.extend(chunk)
    if not data:
        raise HTTPException(422, "File annotation trống.")
    return await run_in_threadpool(import_review_upload, request, run_id, data, media_type == "application/zip")


def require_completed_cvat_jobs(client, task_id):
    jobs = list(client.items("/api/jobs", {"task_id": task_id, "type": "annotation"}))
    if not jobs:
        raise HTTPException(409, "Task CVAT chưa có job gán nhãn.")
    completed = sum(job.get("state") == "completed" for job in jobs)
    if completed != len(jobs):
        raise HTTPException(409, f"CVAT có {completed}/{len(jobs)} job Completed. Hãy lưu nhãn và hoàn tất mọi job trước khi lấy.")


@app.post("/api/runs/{run_id}/review/fetch")
def fetch_corrected_review(run_id: UUID, request: Request):
    check_origin(request)
    dashboard, record, files, task_id = review_context(request, run_id)
    if not dashboard.client.configured or not task_id or record["cvat_status"] != "ready":
        raise HTTPException(409, "Cần liên kết lượt chạy với task CVAT đã nhập pre-label.")
    if record.get("cvat_destination") != dashboard.destination():
        raise HTTPException(409, "Cấu hình CVAT hiện tại khác đích đã lưu cho lượt chạy.")
    try:
        require_completed_cvat_jobs(dashboard.client, task_id)
        sizes = {name: files.dimensions(name) for name in files.names}
        boxes = read_remote_boxes(dashboard.client, task_id, sizes, files.classes)
        require_completed_cvat_jobs(dashboard.client, task_id)
        return store_cvat_review(dashboard, files, "cvat", task_id, sizes, boxes)
    except ReviewError as error:
        raise HTTPException(422, str(error)) from None
    except (CVATError, requests.RequestException):
        raise HTTPException(502, "Không lấy được nhãn từ CVAT. Kiểm tra kết nối và quyền truy cập task.") from None
    except ARTIFACT_ERRORS:
        raise HTTPException(422, "Dữ liệu CVAT hoặc snapshot lượt chạy không hợp lệ.") from None


@app.post("/api/runs/{run_id}/review/evaluate")
def evaluate_corrected_review(run_id: UUID, request: Request):
    check_origin(request)
    dashboard, _, files, _ = review_context(request, run_id)
    try:
        with dashboard.review_lock:
            review = load_review(files)
            if review is None:
                raise HTTPException(409, "Nhập nhãn đã hiệu chỉnh trước khi đánh giá.")
            review["evaluation"] = evaluate_review(files, review)
            save_review(files, review)
        return review_summary(review)
    except ARTIFACT_ERRORS:
        raise HTTPException(422, "Không đối chiếu được nhãn đã hiệu chỉnh với pre-label gốc.") from None


@app.get("/api/runs/{run_id}/images")
def run_images(run_id: UUID, request: Request, offset: int = Query(default=0, ge=0),
               limit: int | None = Query(default=None, ge=1, le=100), q: str = Query(default="", max_length=150)):
    files = completed_files(request, run_id)
    try:
        has_scores = inside(files.root, "prelabels", "predictions.csv").is_file()
    except FileNotFoundError:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None
    size = limit or (len(files.names) if len(files.names) <= 100 else
                     request.app.state.dashboard.processing.gallery_page_size)
    if q:
        query = q.strip().casefold()
        matches = [(index, name) for index, name in enumerate(files.names) if query in name.casefold()]
        page, count = matches[offset:offset + size], len(matches)
    else:
        page = enumerate(files.names[offset:offset + size], offset)
        count = len(files.names)
    return {"images": [{"id": index, "name": name} for index, name in page], "count": count,
            "total": len(files.names), "offset": offset, "page_size": size, "confidence_file": has_scores}


@app.get("/api/runs/{run_id}/images/{image_id}")
def run_image(run_id: UUID, image_id: int, request: Request):
    files = completed_files(request, run_id)
    try:
        path = files.image(files.name(image_id))
        if not path.is_file():
            raise FileNotFoundError
        if path.suffix.lower() in TIFF_FORMATS:
            return Response(tiff_preview(path), media_type="image/png", headers={"X-Content-Type-Options": "nosniff"})
        return FileResponse(path, media_type=guess_type(files.name(image_id))[0] or "application/octet-stream",
                            headers={"X-Content-Type-Options": "nosniff"})
    except FileNotFoundError:
        raise HTTPException(404, "Không tìm thấy ảnh trong lần chạy.") from None
    except ARTIFACT_ERRORS:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None


@app.get("/api/runs/{run_id}/images/{image_id}/predictions")
def run_detections(run_id: UUID, image_id: int, request: Request):
    files = completed_files(request, run_id)
    try:
        name = files.name(image_id)
    except FileNotFoundError:
        raise HTTPException(404, "Ảnh không thuộc lần chạy này.") from None
    try:
        return files.detections(name)
    except ARTIFACT_ERRORS:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None


@app.get("/api/runs/{run_id}/images/{image_id}/corrected")
def run_corrected_detections(run_id: UUID, image_id: int, request: Request):
    dashboard, _, files, _ = review_context(request, run_id)
    try:
        name = files.name(image_id)
    except FileNotFoundError:
        raise HTTPException(404, "Ảnh không thuộc lượt chạy này.") from None
    try:
        with dashboard.review_lock:
            review = load_review(files)
        if review is None:
            raise HTTPException(404, "Lượt chạy này chưa có nhãn sau hiệu chỉnh.")
        return corrected_image_detections(files, name, review)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from None
    except ReviewError as error:
        raise HTTPException(422, str(error)) from None
    except (*ARTIFACT_ERRORS, RecursionError, SyntaxError, IndexError, OverflowError):
        raise HTTPException(422, "Không đọc được nhãn sau hiệu chỉnh hoặc ảnh snapshot.") from None


@app.get("/api/runs/{run_id}/images/{image_id}/ground-truth-comparison")
def run_ground_truth_comparison(run_id: UUID, image_id: int, request: Request):
    dashboard, record, files, _ = review_context(request, run_id)
    try:
        name = files.name(image_id)
    except FileNotFoundError:
        raise HTTPException(404, "Ảnh không thuộc lượt chạy này.") from None

    try:
        with dashboard.review_lock:
            review = load_review(files)
        if review is None:
            return {"available": False, "reason": "Chưa có nhãn sau hiệu chỉnh để đối chiếu."}
        return compare_corrected_with_gt(PROJECT_ROOT, files, record, image_id, name, review)
    except GroundTruthUnavailable as error:
        return {"available": False, "reason": str(error)}
    except FileNotFoundError:
        return {"available": False, "reason": "Ảnh này chưa có bản ghi nhãn sau hiệu chỉnh."}
    except ReviewError as error:
        raise HTTPException(422, str(error)) from None
    except (*ARTIFACT_ERRORS, JSONError, RecursionError, SyntaxError, IndexError, OverflowError):
        raise HTTPException(422, "Không đọc được annotation hoặc ground truth BDD100K của ảnh.") from None


@app.get("/api/runs/{run_id}/review/ground-truth-comparison")
def run_ground_truth_summary(run_id: UUID, request: Request):
    dashboard, record, files, _ = review_context(request, run_id)
    try:
        with dashboard.review_lock:
            review = load_review(files)
        if review is None:
            return {"available": False, "reason": "Chưa có nhãn sau hiệu chỉnh để đối chiếu."}
        if not isinstance(review, dict) or not isinstance(review.get("images"), dict):
            raise ReviewError("Tệp nhãn sau hiệu chỉnh không có danh sách ảnh hợp lệ.")
        return compare_run_with_gt(PROJECT_ROOT, files, record, review)
    except GroundTruthUnavailable as error:
        return {"available": False, "reason": str(error)}
    except ReviewError as error:
        raise HTTPException(422, str(error)) from None
    except (*ARTIFACT_ERRORS, JSONError, RecursionError, SyntaxError, IndexError, OverflowError):
        raise HTTPException(422, "Không đọc được annotation hoặc ground truth BDD100K của lượt chạy.") from None


@app.get("/api/runs/{run_id}/review/approvals")
def run_approval_progress(run_id: UUID, request: Request, status: ApprovalStatus | None = None,
                          q: str = Query(default="", max_length=150), offset: int = Query(default=0, ge=0),
                          limit: int = Query(default=24, ge=1, le=100)):
    dashboard, _, files, _ = review_context(request, run_id)
    try:
        with dashboard.review_lock:
            review = load_review(files)
            _, decisions = read_decisions(files)
        return approval_progress(files, review, decisions, status=status, query=q, offset=offset, limit=limit)
    except ReviewError as error:
        raise HTTPException(422, str(error)) from None
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise HTTPException(422, "Không đọc được annotation hoặc quyết định kiểm duyệt.") from None
    except OSError:
        raise HTTPException(500, "Không thể truy cập tệp kiểm duyệt của lượt chạy.") from None


@app.get("/api/runs/{run_id}/images/{image_id}/approval")
def get_image_approval(run_id: UUID, image_id: int, request: Request):
    return image_approval(run_id, image_id, request)


@app.post("/api/runs/{run_id}/images/{image_id}/approval")
def set_image_approval(run_id: UUID, image_id: int, payload: ImageApprovalInput, request: Request):
    check_origin(request)
    return image_approval(run_id, image_id, request, payload)


def image_approval(run_id, image_id, request, payload=None):
    dashboard, _, files, _ = review_context(request, run_id)
    try:
        name = files.name(image_id)
    except FileNotFoundError:
        raise HTTPException(404, "Ảnh không thuộc lượt chạy này.") from None

    try:
        with dashboard.review_lock:
            review = load_review(files)
            if review is None:
                raise HTTPException(409, "Nhập nhãn sau hiệu chỉnh trước khi lưu quyết định kiểm duyệt.")
            path, decisions, annotation_version, state = approval_state(files, review, image_id, name)
            if payload is None:
                return state
            if payload.status == "approved" and not state["can_approve"]:
                raise HTTPException(409, "Ảnh còn lỗi FAIL. Hãy xử lý lỗi trước khi phê duyệt.")
            if payload.version != state["version"]:
                raise HTTPException(409, "Annotation hoặc quyết định đã thay đổi. Tải lại thông tin ảnh trước khi lưu.")
            saved = save_approval(path, decisions, name, annotation_version, payload.status, payload.note)
            return approval_result(image_id, state["quality_status"], state["issues"], annotation_version, saved)
    except ReviewError as error:
        raise HTTPException(422, str(error)) from None
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise HTTPException(422, "Không đọc được annotation hoặc quyết định kiểm duyệt.") from None
    except OSError:
        raise HTTPException(500, "Không thể truy cập tệp kiểm duyệt của lượt chạy.") from None


@app.get("/api/runs/{run_id}/export")
def run_export(run_id: UUID, request: Request,
               kind: Literal["labels", "predictions", "images", "cvat"] = "cvat",
               part: int | None = Query(default=None, ge=1)):
    files = completed_files(request, run_id)
    task_limit = request.app.state.dashboard.processing.cvat_task_image_limit
    names = None
    if part is not None:
        if kind not in {"images", "cvat"} or (part - 1) * task_limit >= len(files.names):
            raise HTTPException(422, "Phần xuất ảnh hoặc gói CVAT không hợp lệ.")
        names = files.names[(part - 1) * task_limit:part * task_limit]
    elif kind in {"images", "cvat"} and len(files.names) > task_limit:
        raise HTTPException(409, f"Lượt này có nhiều hơn {task_limit} ảnh. Hãy chọn phần cần tải.")
    if kind == "predictions":
        try:
            path = inside(files.root, "prelabels", "predictions.csv")
            if path.is_file():
                return FileResponse(path, filename="predictions.csv")
        except FileNotFoundError:
            pass
        raise HTTPException(404, "Lần chạy này chưa có predictions.csv.")
    with NamedTemporaryFile(prefix="yolo-dashboard-", suffix=".zip", delete=False) as handle:
        target = Path(handle.name)
    try:
        files.export(target, kind, names)
    except Exception as error:
        target.unlink(missing_ok=True)
        if isinstance(error, ARTIFACT_ERRORS):
            raise HTTPException(422, RUN_ARTIFACT_ERROR) from None
        raise
    suffix = f"-part-{part}" if part is not None else ""
    return FileResponse(target, filename=f"{kind}-{run_id.hex}{suffix}.zip", media_type="application/zip",
                        background=BackgroundTask(target.unlink, missing_ok=True))


@app.get("/api/taxonomy")
def get_taxonomy(request: Request):
    try:
        return taxonomy(PROJECT_ROOT, request.app.state.dashboard.mapper)
    except ARTIFACT_ERRORS:
        raise HTTPException(422, REPORT_ARTIFACT_ERROR) from None


@app.get("/api/reports")
def report_catalog(request: Request):
    return request.app.state.dashboard.reports.catalog()


@app.get("/api/reports/{kind}/{report_id}")
def read_report(kind: str, report_id: str, request: Request, image_limit: int | None = Query(default=None, ge=1)):
    try:
        reports = request.app.state.dashboard.reports
        reports.directory(kind, report_id)
    except FileNotFoundError:
        raise HTTPException(404, "Không tìm thấy báo cáo đã lưu.") from None
    try:
        report = reports.read(kind, report_id)
        if image_limit is None:
            return report
        if kind != "evaluation":
            raise HTTPException(422, "Chỉ có thể chọn số ảnh cho báo cáo baseline Evaluation.")
        available = report["cohort_size"]
        if not available or image_limit > available:
            raise HTTPException(422, f"Bộ báo cáo này có {available or 0} ảnh có ground truth.")
        if image_limit == available:
            return report
        inputs = reports.evaluation_inputs(report)
        if inputs is None:
            raise HTTPException(409, "Thiếu dữ liệu prediction hoặc ground truth gốc để tính lại báo cáo.")
        return reports.score_evaluation_subset(report, inputs, image_limit, request.app.state.dashboard.mapper)
    except ARTIFACT_ERRORS:
        raise HTTPException(422, REPORT_ARTIFACT_ERROR) from None


@app.get("/api/reports/{kind}/{report_id}/artifacts/{artifact_id}")
def report_artifact(kind: str, report_id: str, artifact_id: str, request: Request, download: bool = False):
    try:
        path = request.app.state.dashboard.reports.artifact(kind, report_id, artifact_id)
    except FileNotFoundError:
        raise HTTPException(404, "Không tìm thấy artifact đã yêu cầu.") from None
    except ARTIFACT_ERRORS:
        raise HTTPException(422, REPORT_ARTIFACT_ERROR) from None
    image = path.suffix.lower() in {".jpg", ".png"}
    return FileResponse(path, filename=path.name if download or not image else None,
                        headers={"X-Content-Type-Options": "nosniff"})
