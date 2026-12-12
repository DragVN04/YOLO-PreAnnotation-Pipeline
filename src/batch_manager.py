"""Run sequential YOLO chunks with durable checkpoints and a merged output."""

from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from typing import Literal
from zipfile import BadZipFile, ZipFile

from PIL import Image
from pydantic import BaseModel, PositiveInt, model_validator
import yaml

from scripts.inference import InferenceEngine
from src.confidence import load_policy, parse_policy, probability
from src.dashboard_runs import inside
from src.dataset_selector import source_image, valid_image_name
from src.evaluation_io import image_label_names


MIB = 1024 * 1024


class ProcessingSettings(BaseModel):
    default_image_limit: PositiveInt
    default_chunk_size: PositiveInt
    max_chunk_size: PositiveInt
    default_batch_size: PositiveInt
    batch_sizes: list[PositiveInt]
    quick_image_limits: list[PositiveInt]
    large_run_confirmation: PositiveInt
    random_seed: int
    default_imgsz: PositiveInt
    image_sizes: list[PositiveInt]
    device: Literal["auto", "cpu"]
    baseline_confidence: float
    weights: str
    per_class_profile: str
    global_profile: str
    min_free_disk_mib: PositiveInt
    max_image_pixels: PositiveInt
    max_image_mib: PositiveInt
    cvat_task_image_limit: PositiveInt
    gallery_page_size: PositiveInt

    @model_validator(mode="after")
    def validate_defaults(self):
        if (self.default_chunk_size > self.max_chunk_size or self.default_batch_size not in self.batch_sizes
                or self.default_imgsz not in self.image_sizes or not 0 < probability(self.baseline_confidence) <= 1
                or self.gallery_page_size > 100 or not 0 <= self.random_seed <= 4294967295):
            raise ValueError("Invalid dashboard processing defaults")
        return self

    def profiles(self, project, mapper):
        profiles = {"baseline": {"label": "Baseline", "policy": {"mode": "global",
                                                                "global_threshold": self.baseline_confidence}},
                    "custom": {"label": "Ngưỡng tùy chọn", "policy": None}}
        for key, label, source in (("per_class", "Đã tối ưu theo lớp", self.per_class_profile),
                                   ("global", "Đã tối ưu (ngưỡng chung)", self.global_profile)):
            try:
                policy = load_policy(inside(project, source), mapper).config(mapper)
            except (OSError, ValueError):
                continue
            if policy["mode"] == key and policy["global_threshold"] > 0 and all(
                value > 0 for value in policy["per_class"].values()
            ):
                profiles[key] = {"label": label, "policy": policy}
        return profiles


def load_processing(project):
    return ProcessingSettings.model_validate(yaml.safe_load((project / "configs/processing.yaml").read_text(encoding="utf-8")))


def chunked(entries, size):
    for start in range(0, len(entries), size):
        yield entries[start:start + size]


def write_state(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.05)


def read_state(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot_image(archive, source, entry, target, settings):
    if not 0 < entry["bytes"] <= settings.max_image_mib * MIB:
        raise ValueError("Kích thước tệp ảnh vượt giới hạn hoặc ảnh trống.")
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".tmp")
        try:
            if archive:
                if archive.getinfo(entry["source"]).file_size != entry["bytes"]:
                    raise ValueError("Nguồn ảnh đã thay đổi.")
                with archive.open(entry["source"]) as handle, temporary.open("wb") as output:
                    shutil.copyfileobj(handle, output)
            else:
                origin = source_image(source, entry["source"])
                if origin.stat().st_size != entry["bytes"]:
                    raise ValueError("Nguồn ảnh đã thay đổi.")
                shutil.copyfile(origin, temporary)
            if temporary.stat().st_size != entry["bytes"]:
                raise ValueError("Nguồn ảnh đã thay đổi.")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    with Image.open(target) as image:
        if image.width * image.height > settings.max_image_pixels:
            raise ValueError("Ảnh vượt giới hạn pixel.")
        image.load()


def initial_progress(total):
    return {"total": total, "processed": 0, "failed": 0, "remaining": total,
            "bounding_boxes": 0, "chunks_completed": 0, "elapsed_seconds": 0}


def record_chunk(progress, checkpoint):
    summary = checkpoint["summary"] or {}
    processed = summary.get("images_processed", 0)
    failed = len(checkpoint["failed"])
    progress["processed"] += processed
    progress["failed"] += failed
    progress["remaining"] -= processed + failed
    progress["bounding_boxes"] += summary.get("total_predictions", 0)
    progress["chunks_completed"] += 1
    progress["elapsed_seconds"] = round(progress["elapsed_seconds"] + checkpoint["elapsed_seconds"], 3)


def merge_output(run_dir, completed_chunks, available, total, processing):
    fields = ("images_processed", "images_with_predictions", "images_without_predictions", "total_predictions",
              "wall_time_seconds")
    classes = Counter()
    combined = None
    with TemporaryDirectory(dir=run_dir) as temp:
        stage = Path(temp) / "prelabels"
        (stage / "labels").mkdir(parents=True)
        index = {}
        with (stage / "images.txt").open("w", encoding="utf-8") as manifest, (
            stage / "predictions.csv"
        ).open("w", encoding="utf-8", newline="") as scores:
            wrote_header = False
            for chunk_id in completed_chunks:
                directory = run_dir / "chunks" / chunk_id
                chunk = read_state(directory / "checkpoint.json")
                summary = chunk["summary"]
                if summary is None:
                    continue
                if combined is None:
                    combined = {**summary, **dict.fromkeys(fields, 0)}
                for key in fields:
                    combined[key] += summary[key]
                classes.update({row["project_id"]: row["predictions"] for row in summary["classes"]})
                for name in chunk["successful"]:
                    label = Path(name).stem + ".txt"
                    shutil.copyfile(directory / "labels" / label, stage / "labels" / label)
                    manifest.write(name + "\n")
                    index[name] = chunk_id
                with (directory / "predictions.csv").open(encoding="utf-8", newline="") as source:
                    header = source.readline()
                    if not wrote_header:
                        scores.write(header)
                        wrote_header = True
                    shutil.copyfileobj(source, scores)
        write_state(stage / "score_index.json", index)
        combined.update(source=str(run_dir / "images"), max_images=total, images_available=available,
                        wall_time_seconds=round(combined["wall_time_seconds"], 3), processing=processing,
                        classes=[{**row, "predictions": classes[row["project_id"]]} for row in combined["classes"]])
        write_state(stage / "inference_summary.json", combined)
        stage.rename(run_dir / "prelabels")
    return combined


def run_batches(run_dir, plan, mapper, settings, stop, report_progress, log, engine_factory=InferenceEngine):
    """Keep completed chunks immutable and resume from the first uncommitted chunk."""
    processing = plan["processing"]
    entries = plan["images"]
    names = [entry["name"] for entry in entries]
    image_label_names(names)
    if not all(valid_image_name(name) for name in names):
        raise ValueError("Invalid selection manifest")
    output = inside(run_dir, "prelabels")
    if output.is_dir():
        final = read_state(inside(run_dir, "batch_result.json"))
        return {**final, "summary": read_state(inside(output, "inference_summary.json"))}

    chunks = inside(run_dir, "chunks")
    images = inside(run_dir, "images")
    chunks.mkdir(exist_ok=True)
    images.mkdir(exist_ok=True)
    source = Path(plan["source_path"])
    engine = None
    completed_chunks = []
    previous_hashes = set()
    current = initial_progress(len(entries))
    error = None
    archive_file = None
    if plan["archive"]:
        try:
            archive_file = ZipFile(source)
        except (OSError, BadZipFile) as exc:
            log.write(f"Không mở được ZIP nguồn: {exc}\n")
    with archive_file if archive_file is not None else nullcontext(None) as archive:
        for index, members in enumerate(chunked(entries, processing["chunk_size"])):
            chunk_id = f"{index:06d}"
            directory = chunks / chunk_id
            if directory.is_dir():
                checkpoint = read_state(directory / "checkpoint.json")
                if checkpoint["summary"] is not None:
                    previous_hashes.add(checkpoint["summary"]["weights_sha256"])
                record_chunk(current, checkpoint)
                completed_chunks.append(chunk_id)
                continue
            report_progress(current.copy())
            if stop.is_set():
                return None
            started = perf_counter()
            success, failed = [], []
            try:
                disk_required = settings.min_free_disk_mib * MIB + sum(
                    entry["bytes"] for entry in members if not inside(images, entry["name"]).exists())
                if shutil.disk_usage(run_dir).free < disk_required:
                    raise OSError("Không đủ dung lượng trống để xử lý lô tiếp theo.")
                for entry in members:
                    target = inside(images, entry["name"])
                    try:
                        snapshot_image(archive, source, entry, target, settings)
                    except (OSError, ValueError, Image.DecompressionBombError, KeyError, BadZipFile):
                        failed.append(entry["name"])
                    else:
                        success.append(target)
                with TemporaryDirectory(dir=chunks, prefix=".stage-") as temp:
                    stage = Path(temp) / "result"
                    stage.mkdir()
                    summary = None
                    if success:
                        if engine is None:
                            policy = parse_policy(processing["confidence"], mapper)
                            engine = engine_factory(Path(plan["weights"]), mapper, imgsz=processing["imgsz"],
                                                    batch=processing["batch_size"], device=processing["device"],
                                                    conf=policy.global_threshold, policy=policy)
                            if previous_hashes and previous_hashes != {engine.weights_sha256}:
                                raise ValueError("Checkpoint đã thay đổi kể từ khi bắt đầu lượt chạy.")
                        summary = engine.predict(success, stage)
                    checkpoint = {"id": chunk_id, "successful": [path.name for path in success], "failed": failed,
                                  "summary": summary, "elapsed_seconds": round(perf_counter() - started, 3)}
                    write_state(stage / "checkpoint.json", checkpoint)
                    stage.rename(directory)
            except Exception as exc:
                current["failed"] += len(members)
                current["remaining"] -= len(members)
                current["elapsed_seconds"] = round(current["elapsed_seconds"] + perf_counter() - started, 3)
                if "out of memory" in str(exc).lower():
                    error = "GPU hết VRAM. Thử giảm số ảnh mỗi đợt GPU hoặc dùng CPU."
                else:
                    error = "Lượt chạy dừng tại một lô lỗi. Xem nhật ký để biết chi tiết."
                log.write(f"Lỗi lô {index + 1} ({type(exc).__name__}): {exc}\n")
                log.flush()
                break
            record_chunk(current, checkpoint)
            completed_chunks.append(chunk_id)
            log.write(f"Lô {index + 1}: {len(success)} ảnh thành công, {len(failed)} ảnh lỗi.\n")
            for name in failed:
                log.write(f"Không đọc được ảnh: {name}\n")
            log.flush()
    report_progress(current.copy())
    status = ("done" if current["processed"] == current["total"] else
              "partial" if current["processed"] else "failed")
    if status == "failed" and error is None:
        error = "Lượt chạy không có ảnh xử lý thành công. Xem nhật ký để biết chi tiết."
    final = {"status": status, "progress": current, "error": error}
    write_state(inside(run_dir, "batch_result.json"), final)
    summary = merge_output(run_dir, completed_chunks, plan["available"], len(entries), processing) if current["processed"] else None
    return {**final, "summary": summary}
