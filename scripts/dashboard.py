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
from threading import Lock
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4
from zipfile import ZipFile

from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL.Image import DecompressionBombError

from scripts.inference import INPUT_DIR, PROJECT_ROOT, select_images
from src.confidence import load_policy
from src.cvat_archives import IMAGE_PREFIX
from src.cvat_publish import CVATClient, CVATError
from src.dashboard_reports import Reports, taxonomy
from src.dashboard_runs import IMAGE_FORMATS, TIFF_FORMATS, RunFiles, inside, tiff_preview
from src.taxonomy_mapper import TaxonomyMapper


WEB_ROOT = PROJECT_ROOT / "dashboard"
CVAT_ENV_FILE = PROJECT_ROOT / ".env"
PILOT_ZIP = PROJECT_ROOT / "outputs/cvat_pilot/ai_assisted_images.zip"
BENCHMARK = PROJECT_ROOT / "outputs/calibration_validation/baseline_vs_calibrated.csv"
WEIGHTS = PROJECT_ROOT / "yolo26n.pt"
CONFIDENCE_CONFIG = PROJECT_ROOT / "configs/calibrated_inference.yaml"
IMAGE_SIZE = 640
BATCH_SIZE = 8
DEVICE = "auto"
PILOT_LIMIT = 10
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
}
RUN_ARTIFACT_ERROR = "Artifact inference bị thiếu hoặc không hợp lệ. Kiểm tra snapshot ảnh, nhãn và predictions.csv."
REPORT_ARTIFACT_ERROR = "Báo cáo đã lưu thiếu dữ liệu hoặc sai định dạng. Kiểm tra artifact của nguồn này."
ARTIFACT_ERRORS = (OSError, ValueError, TypeError, KeyError, csv.Error, DecompressionBombError)
LOGGER = logging.getLogger(__name__)


class RunInput(BaseModel):
    source: str
    name: str = Field(default="", max_length=80)
    image_limit: int = Field(default=10, ge=1, le=100, strict=True)
    send_to_cvat: bool = False


class Dashboard:
    def __init__(self, root, client, sources):
        self.root = root
        self.client = client
        self.sources = sources
        self.mapper = TaxonomyMapper()
        self.reports = Reports(PROJECT_ROOT / "outputs")
        self.device = os.environ.get("DASHBOARD_DEVICE", DEVICE)
        if self.device not in {"auto", "cpu"}:
            raise ValueError("DASHBOARD_DEVICE phải là auto hoặc cpu.")
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1)

    def directory(self, run_id):
        return inside(self.root, run_id)

    def read(self, run_id):
        with inside(self.directory(run_id), "run.json").open(encoding="utf-8") as file:
            record = json.load(file)
        if (not isinstance(record, dict) or record.get("id") != run_id
                or record.get("status") not in {"queued", "running", "done", "failed"}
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
                        records.append(self.read(run_id))
                    except ARTIFACT_ERRORS:
                        LOGGER.warning("Ignoring unreadable run %s", run_id)
        return sorted(records, key=lambda record: record["created_at"], reverse=True)

    def restore(self):
        for record in reversed(self.records()):
            run_id = record["id"]
            if record["status"] in {"queued", "running"}:
                self.executor.submit(self.prelabel, run_id)
            elif record["status"] == "done" and record["cvat_status"] in CVAT_BUSY:
                self.executor.submit(self.publish, run_id)

    def create(self, payload):
        if payload.source not in self.sources:
            raise HTTPException(400, "Nguồn ảnh đã chọn không khả dụng.")
        if payload.source == "pilot" and payload.image_limit > PILOT_LIMIT:
            raise HTTPException(400, f"Pilot hỗ trợ tối đa {PILOT_LIMIT} ảnh mỗi lần chạy.")
        if payload.send_to_cvat and not self.client.configured:
            raise HTTPException(409, "Cần cấu hình CVAT_ACCESS_TOKEN trước khi tự động gửi.")

        run_id = uuid4().hex
        (self.root / run_id).mkdir(parents=True)
        name = payload.name.strip() or self.sources[payload.source][0]
        record = {"id": run_id, "name": name, "source": payload.source,
                  "source_label": self.sources[payload.source][0], "image_limit": payload.image_limit,
                  "created_at": datetime.now(timezone.utc).isoformat(), "status": "queued",
                  "send_to_cvat": payload.send_to_cvat, "cvat_status": "idle", "requested_device": self.device}
        if payload.send_to_cvat:
            record["cvat_destination"] = self.destination()
        with self.lock:
            self.write(record)
        self.executor.submit(self.prelabel, run_id)
        return public_record(record)

    def snapshot(self, record, run_dir):
        _, path = self.sources[record["source"]]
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
            output = inside(run_dir, "prelabels")
            if not output.is_dir():
                batch = self.snapshot(record, run_dir)
                command = [sys.executable, "-m", "scripts.inference", "--source", str(batch),
                           "--weights", str(WEIGHTS), "--output-dir", str(output),
                           "--imgsz", str(IMAGE_SIZE), "--batch", str(BATCH_SIZE),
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
            if record["status"] != "done":
                raise HTTPException(409, "Cần hoàn tất pre-label trước khi gửi.")
            if record["cvat_status"] in CVAT_BUSY | {"ready"}:
                return public_record(record)
            if not self.client.configured:
                raise HTTPException(409, "Cần cấu hình CVAT_ACCESS_TOKEN trước khi gửi.")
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
    fields = ("id", "name", "source_label", "created_at", "status", "image_limit", "cvat_status")
    result = {key: record[key] for key in fields if key in record}
    if record.get("error"):
        result["error"] = next((message for message in (
            "GPU hết VRAM. Giảm số ảnh mỗi lần chạy hoặc khởi động dashboard ở chế độ CPU.",
            "Không chuẩn bị được ảnh hoặc đọc output inference.",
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
    candidates = {"pilot": ("BDD100K · Pilot", PILOT_ZIP), "val": ("BDD100K · Validation", INPUT_DIR)}
    custom_path = os.environ.get("DASHBOARD_IMAGES_DIR")
    if custom_path:
        candidates["local"] = ("Thư mục ảnh local", Path(custom_path).resolve())
    sources = {key: value for key, value in candidates.items() if value[1].exists()}
    dashboard = app.state.dashboard = Dashboard(root, client, sources)
    dashboard.restore()
    try:
        yield
    finally:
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
    try:
        policy = load_policy(CONFIDENCE_CONFIG, dashboard.mapper).config(dashboard.mapper)
    except (OSError, ValueError):
        policy = None
    return {"sources": [{"id": key, "label": value[0], "max_images": PILOT_LIMIT if key == "pilot" else 100}
                        for key, value in dashboard.sources.items()],
            "cvat_configured": dashboard.client.configured, "class_count": len(dashboard.mapper.classes),
            "dataset": dashboard.mapper.metadata["source_dataset"],
            "model": {"family": dashboard.mapper.metadata["model_family"], "weights": WEIGHTS.name,
                      "weights_present": WEIGHTS.is_file(), "confidence": policy,
                      "confidence_config": f"configs/{CONFIDENCE_CONFIG.name}",
                      "imgsz": IMAGE_SIZE, "batch": BATCH_SIZE, "device": dashboard.device}}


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


def completed_files(request, run_id):
    dashboard = request.app.state.dashboard
    try:
        record = dashboard.read(run_id.hex)
    except FileNotFoundError:
        raise HTTPException(404, "Không tìm thấy lần chạy.") from None
    except ARTIFACT_ERRORS:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None
    if record["status"] != "done":
        raise HTTPException(409, "Kết quả có sau khi inference hoàn tất.")
    try:
        return RunFiles(dashboard.directory(run_id.hex), dashboard.mapper)
    except ARTIFACT_ERRORS:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None


@app.get("/api/runs/{run_id}/images")
def run_images(run_id: UUID, request: Request):
    files = completed_files(request, run_id)
    try:
        has_scores = inside(files.root, "prelabels", "predictions.csv").is_file()
    except FileNotFoundError:
        raise HTTPException(422, RUN_ARTIFACT_ERROR) from None
    return {"images": [{"id": index, "name": name} for index, name in enumerate(files.names)],
            "count": len(files.names), "confidence_file": has_scores}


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


@app.get("/api/runs/{run_id}/export")
def run_export(run_id: UUID, request: Request,
               kind: Literal["labels", "predictions", "images", "cvat"] = "cvat"):
    files = completed_files(request, run_id)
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
        files.export(target, kind)
    except Exception as error:
        target.unlink(missing_ok=True)
        if isinstance(error, ARTIFACT_ERRORS):
            raise HTTPException(422, RUN_ARTIFACT_ERROR) from None
        raise
    return FileResponse(target, filename=f"{kind}-{run_id.hex}.zip", media_type="application/zip",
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
def read_report(kind: str, report_id: str, request: Request):
    try:
        reports = request.app.state.dashboard.reports
        reports.directory(kind, report_id)
    except FileNotFoundError:
        raise HTTPException(404, "Không tìm thấy báo cáo đã lưu.") from None
    try:
        return reports.read(kind, report_id)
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
