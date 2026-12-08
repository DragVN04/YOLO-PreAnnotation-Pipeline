"""Package existing YOLO output and publish a batch to the CVAT task API."""

from pathlib import Path
import re
from time import monotonic, sleep
from urllib.parse import quote, urlsplit

import requests

from src.cvat_archives import write_image_archive, write_yolo_archive
from src.taxonomy_mapper import TaxonomyMapper


YOLO_FORMAT = "Ultralytics YOLO Detection 1.0"


class CVATError(RuntimeError):
    pass


class CVATClient:
    def __init__(self, host, token, project_id=None, org="", poll_interval=2, poll_timeout=300):
        url = urlsplit(host)
        local = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not url.hostname or re.search(r"[\\\s]", host) or url.username or url.password or url.path not in ("", "/")
                or url.query or url.fragment or not (url.scheme == "https" or local and url.scheme == "http")):
            raise ValueError("CVAT_SERVER_URL phải là URL gốc HTTPS của CVAT, ví dụ https://app.cvat.ai.")
        self.host = host.rstrip("/")
        self.configured = bool(token)
        self._token = token
        self.project_id = project_id
        self.org = org
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self.session = requests.Session()
        self.session.headers.update(Authorization=f"Bearer {token}", Accept="application/vnd.cvat+json")
        if org:
            self.session.headers["X-Organization"] = org

    def redact(self, text):
        return text.replace(self._token, "[đã ẩn]") if self._token else text

    def request(self, method, path, *, params=None, **kwargs):
        response = self.session.request(method, self.host + path, params=params,
                                        timeout=(10, 120), allow_redirects=False, **kwargs)
        if response.status_code >= 300:
            raise CVATError(f"CVAT trả về HTTP {response.status_code}.")
        return response.json() if response.content else {}

    def items(self, path, params):
        page = 1
        while True:
            result = self.request("GET", path, params={**params, "page": page, "page_size": 100})
            yield from result["results"]
            if not result.get("next"):
                return
            page += 1

    def ensure_task(self, name, class_names):
        scope = {"org": self.org}
        if self.project_id is not None:
            scope["project_id"] = self.project_id
        existing = [task for task in self.items("/api/tasks", {**scope, "search": name}) if task["name"] == name]
        if existing:
            if len(existing) != 1:
                raise CVATError("Có nhiều task CVAT cùng tên lần chạy. Hãy kiểm tra trên CVAT.")
            return existing[0]["id"]

        payload = {"name": name}
        if self.project_id is None:
            payload["labels"] = [{"name": label, "type": "rectangle"} for label in class_names]
        else:
            labels = {label["name"]: label["type"] for label in self.items("/api/labels", scope)}
            if any(labels.get(name) not in ("any", "rectangle") for name in class_names):
                raise CVATError("Project CVAT cần có đủ 8 lớp trong taxonomy và hỗ trợ bounding box.")
            payload["project_id"] = self.project_id
        return self.request("POST", "/api/tasks", params={"org": self.org}, json=payload)["id"]

    def await_request(self, request_id):
        deadline = monotonic() + self.poll_timeout
        while True:
            result = self.request("GET", "/api/requests/" + quote(request_id, safe=""))
            if result["status"] == "finished":
                return True
            if result["status"] in {"failed", "canceled"}:
                return False
            if monotonic() >= deadline:
                raise CVATError("CVAT vẫn đang xử lý. Bấm thử lại để tiếp tục theo dõi yêu cầu đã gửi.")
            sleep(self.poll_interval)

    def publish(self, record, run_dir, update):
        mapper = TaxonomyMapper()
        batch = run_dir / "images"
        predictions = run_dir / "prelabels"
        names = (predictions / "images.txt").read_text(encoding="utf-8").splitlines()
        task_name = f"YOLO · {record['name']} · {record['id']}"
        task_id = record.get("cvat_task_id") or self.ensure_task(task_name, [row.bdd_name for row in mapper.classes])
        if type(task_id) is not int or task_id < 1:
            raise CVATError("CVAT trả về ID task không hợp lệ.")
        update(cvat_task_id=task_id, cvat_status="uploading")
        api_task = f"/api/tasks/{task_id}"

        if not record.get("cvat_images_ready"):
            request_id = record.get("cvat_data_request")
            if not request_id:
                requests_scope = {"task_id": task_id, "action": "create", "org": self.org}
                active = next((rq for rq in self.items("/api/requests", requests_scope)
                               if rq["status"] in {"queued", "started"}), None)
                if active:
                    request_id = active["id"]
                elif self.request("GET", api_task)["data"] is None:
                    archive = run_dir / "images.zip"
                    write_image_archive(archive, batch, names)
                    with archive.open("rb") as file:
                        response = self.request("POST", api_task + "/data/",
                                                files={"client_files[0]": (archive.name, file, "application/zip")},
                                                data={"image_quality": 90, "sorting_method": "lexicographical"})
                    request_id = response["rq_id"]
                update(cvat_data_request=request_id)
            if request_id:
                if not self.await_request(request_id):
                    update(cvat_data_request=None)
                    raise CVATError("CVAT không xử lý được ảnh của lô này. Xem mục Requests trong CVAT.")
            if self.request("GET", api_task + "/data/meta")["size"] != len(names):
                raise CVATError("Số ảnh trong task CVAT khác số ảnh đã pre-label.")
            update(cvat_images_ready=True)

        update(cvat_status="importing")
        request_id = record.get("cvat_annotation_request")
        if not request_id:
            requests_scope = {"task_id": task_id, "action": "import", "target": "task",
                              "subresource": "annotations", "org": self.org}
            active = next((rq for rq in self.items("/api/requests", requests_scope)
                           if rq["status"] in {"queued", "started", "finished"}), None)
            if active:
                request_id = active["id"]
            else:
                archive = run_dir / "annotations.zip"
                write_yolo_archive(archive, batch, names,
                                   lambda name: (predictions / "labels" / (Path(name).stem + ".txt")).read_bytes(),
                                   mapper)
                with archive.open("rb") as file:
                    response = self.request("POST", api_task + "/annotations/",
                                            params={"format": YOLO_FORMAT, "location": "local", "use_default_location": "false"},
                                            files={"annotation_file": (archive.name, file, "application/zip")})
                request_id = response["rq_id"]
            update(cvat_annotation_request=request_id)
        if not self.await_request(request_id):
            update(cvat_annotation_request=None)
            raise CVATError("CVAT không nhập được nhãn. Xem mục Requests trong CVAT rồi thử lại.")
        url = f"{self.host}/tasks/{task_id}"
        try:
            jobs = self.request("GET", "/api/jobs", params={"task_id": task_id, "type": "annotation", "page_size": 2})
            if jobs["count"] == 1:
                job_id = jobs["results"][0]["id"]
                if type(job_id) is int and job_id > 0:
                    url += f"/jobs/{job_id}"
        except (CVATError, requests.RequestException):
            pass  # The task link still works when the token cannot list jobs.
        update(cvat_status="ready", cvat_url=url)
