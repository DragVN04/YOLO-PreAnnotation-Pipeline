import csv
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image

from scripts.dashboard import app, configured_cvat_client
from src.dashboard_reports import QUALITY, RATES, TIMES, Reports


class DashboardApiTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = self.root / "runs"
        self.images = self.root / "local"
        self.images.mkdir()
        environment = patch.dict(os.environ, {"DASHBOARD_RUNS_DIR": str(self.runs),
                                              "DASHBOARD_IMAGES_DIR": str(self.images),
                                              "CVAT_ACCESS_TOKEN": "", "CVAT_PROJECT_ID": "",
                                              "CVAT_SERVER_URL": "https://cvat.example", "CVAT_ORG": ""})
        environment.start()
        self.addCleanup(environment.stop)
        self.client = TestClient(app, base_url="http://127.0.0.1")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.dashboard = app.state.dashboard
        self.dashboard.reports = Reports(self.root / "reports")
        self.run = uuid4().hex
        self.directory = self.runs / self.run
        self.batch = self.directory / "images"
        self.prelabels = self.directory / "prelabels"
        self.labels = self.prelabels / "labels"
        self.batch.mkdir(parents=True)
        self.labels.mkdir(parents=True)
        Image.new("RGB", (240, 120)).save(self.batch / "street.jpg")
        Image.new("RGB", (120, 240)).save(self.batch / "empty.jpg")
        (self.prelabels / "images.txt").write_text("street.jpg\nempty.jpg\n", encoding="utf-8")
        self.label = self.labels / "street.txt"
        self.label.write_text("2 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        (self.labels / "empty.txt").touch()
        self.predictions = self.prelabels / "predictions.csv"
        self.write_scores("street.jpg", "labels/street.txt", 1, 2, 0.875)
        self.record = {"id": self.run, "name": '<img src=x onerror="alert(1)">', "status": "done",
                       "cvat_status": "idle", "created_at": "2026-12-06T00:00:00Z"}
        self.dashboard.write(self.record)
        self.path = "/api/runs/" + self.run

    def write_scores(self, *row):
        with self.predictions.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("image", "label_file", "label_line", "project_id", "confidence"))
            writer.writerow(row)

    def test_cvat_dotenv_config_and_log_redaction(self):
        dotenv = self.root / ".env"
        token = "example-${not_expanded}"
        dotenv.write_text(f'CVAT_ACCESS_TOKEN="{token}"\nCVAT_SERVER_URL=https://files.example/\n'
                          'CVAT_PROJECT_ID=17\nCVAT_ORG=demo\n', encoding="utf-8-sig")
        with patch("scripts.dashboard.CVAT_ENV_FILE", dotenv), patch.dict(os.environ, clear=True):
            client = configured_cvat_client()
            self.addCleanup(client.session.close)
            self.assertTrue(client.configured)
            self.assertEqual(client.host, "https://files.example")
            self.assertEqual(client.session.headers["Authorization"], f"Bearer {token}")
            self.assertEqual((client.project_id, client.org), (17, "demo"))
            self.assertNotIn("CVAT_ACCESS_TOKEN", os.environ)
            with patch.dict(os.environ, {"CVAT_ACCESS_TOKEN": "", "CVAT_SERVER_URL": "https://override.example"}):
                override = configured_cvat_client()
                self.addCleanup(override.session.close)
                self.assertFalse(override.configured)
                self.assertEqual(override.host, "https://override.example")
            dotenv.write_text(f"CVAT_TOKEN={token}\n", encoding="utf-8")
            legacy = configured_cvat_client()
            self.addCleanup(legacy.session.close)
            self.assertEqual(legacy.session.headers["Authorization"], f"Bearer {token}")
        (self.directory / "inference.log").write_text(token, encoding="utf-8")
        with patch.object(self.dashboard, "client", client):
            self.assertEqual(self.client.get("/api/config").json()["cvat_configured"], True)
            self.assertNotIn(token, self.client.get("/api/config").text)
            self.assertEqual(self.client.get(self.path + "/log").text, "[đã ẩn]")

    def test_local_submission_validation_and_origin(self):
        with patch.object(self.dashboard.executor, "submit") as queue:
            regular = {"source": "local", "image_limit": 1, "name": "Demo"}
            self.assertEqual(self.client.post("/api/runs", json=regular, headers={"origin": "https://example.org"}).status_code, 403)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "image_limit": 101}).status_code, 422)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "image_limit": True}).status_code, 422)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "source": str(self.root)}).status_code, 400)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "send_to_cvat": True}).status_code, 409)
            self.dashboard.sources["pilot"] = ("Pilot", self.root / "pilot.zip")
            self.assertEqual(self.client.post("/api/runs", json={**regular, "source": "pilot", "image_limit": 11}).status_code, 400)
            response = self.client.post("/api/runs", json=regular, headers={"origin": "http://127.0.0.1"})
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()["status"], "queued")
            queue.assert_called_once_with(self.dashboard.prelabel, response.json()["id"])

    def test_gallery_uses_snapshot_dimensions_line_and_class(self):
        manifest = self.client.get(self.path + "/images").json()
        self.assertEqual([image["name"] for image in manifest["images"]], ["street.jpg", "empty.jpg"])
        hit = self.client.get(self.path + "/images/0/predictions").json()
        self.assertEqual((hit["width"], hit["height"]), (240, 120))
        self.assertEqual(hit["detections"], [{"line": 1, "project_id": 2, "class_name": "car",
                                             "confidence": 0.875, "bbox_xyxy": [60, 30, 180, 90]}])
        self.assertEqual(self.client.get(self.path + "/images/1/predictions").json()["detections"], [])
        self.assertEqual(self.client.get(self.path + "/images/0").headers["content-type"], "image/jpeg")
        self.assertEqual(self.client.get(self.path + "/images/99/predictions").status_code, 404)
        self.assertEqual(self.client.get(self.path + "/images/-1").status_code, 404)

    def test_empty_missing_and_invalid_labels_and_confidence(self):
        self.predictions.unlink()
        self.assertIsNone(self.client.get(self.path + "/images/0/predictions").json()["detections"][0]["confidence"])
        self.write_scores("street.jpg", "labels/street.txt", 1, 2, "")
        self.assertIsNone(self.client.get(self.path + "/images/0/predictions").json()["detections"][0]["confidence"])
        self.predictions.write_text("not,a,score\n", encoding="utf-8")
        self.assertEqual(self.client.get(self.path + "/images/0/predictions").status_code, 422)
        self.write_scores("street.jpg", "labels/empty.txt", 1, 2, 0.875)
        self.assertEqual(self.client.get(self.path + "/images/0/predictions").status_code, 422)
        self.label.write_text("99 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        self.assertEqual(self.client.get(self.path + "/images/0/predictions").status_code, 422)
        self.label.unlink()
        self.assertEqual(self.client.get(self.path + "/images/0/predictions").status_code, 422)
        self.assertEqual(self.client.get(self.path + "/export?kind=cvat").status_code, 422)

    def test_exports_use_actual_bytes_and_empty_five_column_yolo(self):
        for kind in ("images", "labels", "cvat"):
            response = self.client.get(self.path + "/export", params={"kind": kind})
            self.assertEqual(response.status_code, 200)
            with ZipFile(BytesIO(response.content)) as archive:
                self.assertIsNone(archive.testzip())
                if kind == "cvat":
                    self.assertIn(b"2: car", archive.read("data.yaml"))
                    self.assertEqual(archive.read("labels/val/empty.txt"), b"")
                    self.assertEqual(len(archive.read("labels/val/street.txt").split()), 5)
                    self.assertEqual(archive.read("images/val/street.jpg"), (self.batch / "street.jpg").read_bytes())
        self.assertEqual(self.client.get(self.path + "/export?kind=predictions").content, self.predictions.read_bytes())

    def test_missing_conflict_traversal_and_public_fields(self):
        self.assertEqual(self.client.get("/api/runs/" + uuid4().hex + "/images").status_code, 404)
        self.assertEqual(self.client.get("/api/runs/not-a-uuid/images").status_code, 422)
        self.dashboard.update(self.run, status="running")
        self.assertEqual(self.client.get(self.path + "/images").status_code, 409)
        self.assertEqual(self.client.post(self.path + "/cvat").status_code, 409)
        self.dashboard.update(self.run, status="done", cvat_status="ready", cvat_url="javascript:alert(1)",
                              cvat_destination={"host": "https://cvat.example", "token": "sensitive"},
                              error=str(self.root), cvat_error="Bearer private-token")
        result = self.client.get("/api/runs").json()[0]
        self.assertEqual(result["name"], self.record["name"])
        for value in ("token", "cvat_url", "cvat_destination", str(self.root)):
            self.assertNotIn(value, json.dumps(result))
        (self.prelabels / "images.txt").write_text("../private.jpg\n", encoding="utf-8")
        self.assertEqual(self.client.get(self.path + "/images").status_code, 422)

    def test_retry_queues_once_and_only_ready_link_is_exposed(self):
        self.dashboard.update(self.run, cvat_status="failed", cvat_task_id=91)
        with patch.object(self.dashboard.client, "configured", True), patch.object(self.dashboard.executor, "submit") as queue:
            for _ in range(2):
                response = self.client.post(self.path + "/cvat")
                self.assertEqual(response.status_code, 202)
                self.assertEqual(response.json()["cvat_status"], "queued")
                self.assertNotIn("cvat_url", response.json())
            queue.assert_called_once_with(self.dashboard.publish, self.run)
        self.assertEqual(self.dashboard.read(self.run)["cvat_task_id"], 91)
        self.dashboard.update(self.run, cvat_status="ready", cvat_url="https://cvat.example/tasks/91/jobs/12")
        self.assertEqual(self.client.get("/api/runs").json()[0]["cvat_url"], "https://cvat.example/tasks/91/jobs/12")

    def test_restore_requeues_active_work_and_keeps_completed_runs(self):
        self.dashboard.update(self.run, status="running")
        with patch.object(self.dashboard.executor, "submit") as queue:
            self.dashboard.restore()
            queue.assert_called_once_with(self.dashboard.prelabel, self.run)
        self.dashboard.update(self.run, status="done", cvat_status="importing")
        with patch.object(self.dashboard.executor, "submit") as queue:
            self.dashboard.restore()
            queue.assert_called_once_with(self.dashboard.publish, self.run)
        self.dashboard.update(self.run, status="done", cvat_status="failed")
        with patch.object(self.dashboard.executor, "submit") as queue:
            self.dashboard.restore()
            queue.assert_not_called()

    def test_reports_validate_catalog_json_csv_and_allowlist(self):
        self.assertEqual(self.client.get("/api/reports").json()["evaluation"], [])
        path = "/api/reports/evaluation/evaluation"
        self.assertEqual(self.client.get(path).status_code, 404)
        report = self.dashboard.reports.root / "evaluation"
        report.mkdir(parents=True)
        (report / "baseline_metrics.json").write_text("{broken", encoding="utf-8")
        self.assertEqual(self.client.get(path).status_code, 422)
        (report / "baseline_metrics.json").write_text(json.dumps({
            "total_images": 1, "micro": {"tp": 0, "precision": None}, "configuration": {"prediction_run": str(self.root)},
        }), encoding="utf-8")
        result = self.client.get(path).json()
        self.assertEqual(result["micro"]["tp"], 0)
        self.assertIsNone(result["micro"]["precision"])
        self.assertIsNone(result["prediction"])
        (report / "per_class_metrics.csv").write_text("class_name,tp\ncar,invalid\n", encoding="utf-8")
        self.assertEqual(self.client.get(path).status_code, 422)
        self.assertEqual(self.client.get(path + "/artifacts/baseline_metrics.json").status_code, 404)
        self.assertEqual(self.client.get("/api/reports/evaluation/%2e%2e").status_code, 404)
        self.assertEqual(self.client.get(path + "/artifacts/%2e%2e%2f.env").status_code, 404)

    def test_pilot_rejects_unverified_or_invalid_timing_without_losing_quality(self):
        report = self.dashboard.reports.root / "benchmark"
        report.mkdir(parents=True)
        file = report / "benchmark_comparison.csv"
        url = "/api/reports/benchmark/benchmark"
        summary = {"status": "pilot_only", "time": {"by_arm": {"manual": {}, "ai_assisted": {}},
                   "time_saved_pct": 30, "synthetic_rows": 1}}
        for invalid_value, synthetic_count in (("estimated", 0), ("12", 1), ("", 0), ("12", 0)):
            with self.subTest(invalid_value=invalid_value, synthetic_count=synthetic_count):
                summary["time"]["synthetic_rows"] = synthetic_count
                (report / "benchmark_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                with file.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=("arm", "images", *QUALITY, *RATES, *TIMES))
                    writer.writeheader()
                    for arm in ("manual", "ai_assisted"):
                        writer.writerow({"arm": arm, "images": 1, "f1": 0.5, **dict.fromkeys(TIMES, invalid_value)})
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
                result = response.json()
                expected = invalid_value == "12" and synthetic_count == 0
                self.assertEqual(result["timing"]["verified"], expected)
                self.assertEqual(result["timing"]["time_saved_pct"], 30 if expected else None)
                self.assertEqual(result["rows"][0]["annotation_seconds"], 12 if expected else None)
                self.assertEqual(result["rows"][0]["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
