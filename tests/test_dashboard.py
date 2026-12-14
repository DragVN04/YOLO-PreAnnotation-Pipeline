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
from src.dataset_selector import DatasetSource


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
        self.assertEqual(self.client.post("/api/runs", json={"source": "local"}).status_code, 400)
        Image.new("RGB", (12, 8)).save(self.images / "local.jpg")
        with patch.object(self.dashboard.executor, "submit") as queue:
            regular = {"source": "local", "image_limit": 1, "name": "Demo"}
            self.assertEqual(self.client.post("/api/runs", json=regular, headers={"origin": "https://example.org"}).status_code, 403)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "image_limit": 101}).status_code, 422)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "image_limit": True}).status_code, 422)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "source": str(self.root)}).status_code, 400)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "send_to_cvat": True}).status_code, 409)
            self.dashboard.sources["pilot"] = DatasetSource("Pilot", self.root / "pilot.zip", "pilot", archive=True)
            self.assertEqual(self.client.post("/api/runs", json={**regular, "source": "pilot", "image_limit": 11}).status_code, 400)
            response = self.client.post("/api/runs", json=regular, headers={"origin": "http://127.0.0.1"})
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()["status"], "queued")
            queue.assert_called_once_with(self.dashboard.prelabel, response.json()["id"])

    def test_all_images_confirmation_and_effective_processing(self):
        for name in ("c.jpg", "a.jpg", "b.jpg"):
            Image.new("RGB", (12, 8)).save(self.images / name)
        options = self.dashboard.processing.model_copy(update={"large_run_confirmation": 3, "cvat_task_image_limit": 2})
        request = {"source": "local", "scope": "all", "sampling": "random", "seed": 81,
                   "confidence_profile": "custom", "confidence": 0.75, "batch_size": 2, "chunk_size": 2}
        with patch.object(self.dashboard, "processing", options), patch.object(self.dashboard.executor, "submit") as queue:
            self.assertEqual(self.client.post("/api/runs", json=request).status_code, 409)
            request["confirm_large"] = True
            self.assertEqual(self.client.post("/api/runs", json={**request, "batch_size": 3}).status_code, 422)
            self.assertEqual(self.client.post("/api/runs", json={**request, "confidence": None}).status_code, 422)
            with patch.object(self.dashboard.client, "configured", True):
                self.assertEqual(self.client.post("/api/runs", json={**request, "send_to_cvat": True}).status_code, 409)
            response = self.client.post("/api/runs", json=request)
            self.assertEqual(response.status_code, 202)
            run = response.json()
            self.assertEqual((run["image_limit"], run["processing"]["seed"], run["processing"]["batch_size"]), (3, 81, 2))
            self.assertEqual(run["processing"]["confidence"], {"mode": "global", "global_threshold": 0.75})
            manifest = json.loads((self.runs / run["id"] / "selection.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(row["name"] for row in manifest["images"]), ["a.jpg", "b.jpg", "c.jpg"])
            self.assertEqual(self.client.get("/api/runs").json()[0], run)
            queue.assert_called_once()

    def test_paginated_search_and_split_export_for_partial_run(self):
        self.dashboard.update(self.run, status="partial")
        page = self.client.get(self.path + "/images?limit=1&offset=1").json()
        self.assertEqual((page["count"], page["offset"], page["images"]), (2, 1, [{"id": 1, "name": "empty.jpg"}]))
        page = self.client.get(self.path + "/images?q=EMPTY").json()
        self.assertEqual((page["total"], page["count"], page["images"][0]["id"]), (2, 1, 1))
        options = self.dashboard.processing.model_copy(update={"cvat_task_image_limit": 1})
        with patch.object(self.dashboard, "processing", options), patch.object(self.dashboard.client, "configured", True):
            self.assertEqual(self.client.post(self.path + "/cvat").status_code, 409)
            self.assertEqual(self.client.get(self.path + "/export?kind=cvat").status_code, 409)
            self.assertEqual(self.client.get(self.path + "/export?kind=cvat&part=3").status_code, 422)
            content = self.client.get(self.path + "/export?kind=cvat&part=2").content
            with ZipFile(BytesIO(content)) as archive:
                self.assertIn("images/val/empty.jpg", archive.namelist())
                self.assertNotIn("images/val/street.jpg", archive.namelist())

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

    def test_corrected_review_import_and_evaluate_the_selected_run(self):
        url = self.path + "/review"
        original = self.label.read_bytes()
        self.dashboard.update(self.run, cvat_task_id=102)
        xml = (
            b'<annotations><meta><task><id>102</id></task></meta>'
            b'<image name="images/val/street.jpg" width="240" height="120">'
            b'<box label="car" xtl="60" ytl="30" xbr="180" ybr="90"/></image>'
            b'<image name="empty.jpg" width="120" height="240">'
            b'<box label="person" xtl="0" ytl="0" xbr="20" ybr="40"/></image></annotations>'
        )
        self.assertEqual(self.client.post(url + "/evaluate").status_code, 409)
        self.assertIsNone(self.client.get(url).json()["annotation"])
        for source in (xml.replace(b"<id>102", b"<id>103"), xml.replace(b"empty.jpg", b"other.jpg"),
                       b'<!DOCTYPE annotations [<!ENTITY boom "value">]><annotations>&boom;</annotations>'):
            self.assertEqual(self.client.post(url + "/upload", content=source,
                                             headers={"Content-Type": "application/xml"}).status_code, 422)
        self.assertEqual(self.client.post(url + "/upload", content=xml, headers={
            "Content-Type": "application/xml", "Origin": "https://wrong.example",
        }).status_code, 403)
        archive = BytesIO()
        with ZipFile(archive, "w") as file:
            file.writestr("annotations.xml", xml)
        imported = self.client.post(url + "/upload", content=archive.getvalue(),
                                    headers={"Content-Type": "application/zip"})
        self.assertEqual(imported.status_code, 200)
        self.assertEqual((imported.json()["task_id"], imported.json()["bbox_count"]), (102, 2))
        self.assertIsNone(imported.json()["evaluation"])
        score = self.client.post(url + "/evaluate").json()["evaluation"]
        self.assertEqual((score["initial_boxes"], score["final_boxes"], score["unchanged"], score["added"]), (1, 2, 1, 1))
        self.assertEqual(self.client.get(url).json()["annotation"]["evaluation"], score)
        self.assertEqual(self.label.read_bytes(), original)
        self.assertEqual(self.client.get("/api/runs/" + uuid4().hex + "/review").status_code, 404)

    def test_ground_truth_comparison_diagnoses_errors_for_verified_bdd100k_image(self):
        endpoint = self.path + "/images/0/ground-truth-comparison"
        project = self.root / "dataset"
        bdd = project / "data/raw/bdd100k"
        reference = bdd / "images/100k/val/street.jpg"
        reference.parent.mkdir(parents=True)
        reference.write_bytes((self.batch / "street.jpg").read_bytes())
        labels = bdd / "labels/bdd100k_labels_images_val.json"
        labels.parent.mkdir()
        expected = [(20, 20, 60, 50), (90, 20, 130, 45), (160, 20, 180, 40), (200, 20, 230, 50)]
        labels.write_text(json.dumps([{"name": "street.jpg", "labels": [
            {"category": "car", "box2d": dict(zip(("x1", "y1", "x2", "y2"), box))} for box in expected
        ]}]), encoding="utf-8")
        self.dashboard.update(self.run, source="val")

        def normalized(class_id, box):
            return [class_id, *(value / scale for value, scale in zip(box, (240, 120, 240, 120)))]

        annotation = self.directory / "corrected_annotations.json"
        annotation.write_text(json.dumps({"images": {"street.jpg": {"width": 240, "height": 120, "boxes": [
            normalized(2, expected[0]), normalized(0, expected[1]), normalized(2, (150, 20, 170, 40)),
        ]}}}), encoding="utf-8")
        self.label.write_text(f"2 {40 / 240} {35 / 120} {40 / 240} {30 / 120}\n", encoding="utf-8")
        original = annotation.read_bytes(), self.label.read_bytes(), labels.read_bytes()
        with patch("scripts.dashboard.PROJECT_ROOT", project):
            response = self.client.get(endpoint)
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertTrue(result["available"])
            self.assertEqual(result["summary"], {"corrected_count": 3, "ground_truth_count": 4, "matched": 1,
                                                 "fp": 2, "fn": 3, "missing_object": 1, "classification_error": 1,
                                                 "localization_error": 1, "duplicate_detection": 0, "false_detection": 0})
            issues = {item["type"]: item for item in result["issues"]}
            self.assertEqual(issues["classification_error"]["corrected"]["class_name"], "person")
            self.assertEqual(issues["classification_error"]["ground_truth"]["class_name"], "car")
            self.assertAlmostEqual(issues["localization_error"]["iou"], 1 / 3)
            self.assertIsNone(issues["missing_object"]["corrected"])
            self.assertEqual(issues["missing_object"]["ground_truth"]["line"], 4)
            run_comparison = self.path + "/review/ground-truth-comparison"
            aggregate_response = self.client.get(run_comparison)
            self.assertEqual(aggregate_response.status_code, 200)
            aggregate = aggregate_response.json()
            self.assertEqual((aggregate["images_total"], aggregate["images_compared"]), (2, 1))
            self.assertEqual(aggregate["summary"], result["summary"])
            self.assertEqual(aggregate["images"][0], {
                "image_id": 0, "name": "street.jpg", "summary": result["summary"], "reason": None,
                "before_summary": {"matched": 1, "fp": 0, "fn": 3}, "before_reason": None,
            })
            self.assertEqual(aggregate["paired"], {
                "images_compared": 1, "before": {"matched": 1, "fp": 0, "fn": 3},
                "after": {"matched": 1, "fp": 2, "fn": 3},
            })
            self.assertEqual(aggregate["images"][1]["image_id"], 1)
            self.assertIsNone(aggregate["images"][1]["summary"])
            self.assertTrue(aggregate["images"][1]["reason"])
            self.assertEqual((annotation.read_bytes(), self.label.read_bytes(), labels.read_bytes()), original)

            (reference.parent / "empty.jpg").write_bytes((self.batch / "empty.jpg").read_bytes())
            ground_truth = json.loads(labels.read_text(encoding="utf-8"))
            ground_truth.append({"name": "empty.jpg", "labels": [
                {"category": "person", "box2d": {"x1": 10, "y1": 10, "x2": 40, "y2": 40}},
            ]})
            labels.write_text(json.dumps(ground_truth), encoding="utf-8")
            corrected = json.loads(annotation.read_text(encoding="utf-8"))
            corrected["images"]["empty.jpg"] = {"width": 120, "height": 240, "boxes": []}
            annotation.write_text(json.dumps(corrected), encoding="utf-8")
            (self.labels / "empty.txt").unlink()
            partial = self.client.get(run_comparison).json()
            self.assertEqual(partial["images_compared"], 2)
            self.assertEqual(partial["summary"]["fn"], 4)
            self.assertEqual(partial["paired"], aggregate["paired"])
            self.assertIsNone(partial["images"][1]["before_summary"])
            self.assertIsNotNone(partial["images"][1]["before_reason"])

            Image.new("RGB", (240, 120), "white").save(reference)
            self.assertFalse(self.client.get(endpoint).json()["available"])
            self.assertEqual(self.client.get(run_comparison).json()["paired"]["images_compared"], 0)
            self.dashboard.update(self.run, source="local")
            self.assertFalse(self.client.get(endpoint).json()["available"])
            self.assertFalse(self.client.get(run_comparison).json()["available"])

    def test_visual_qa_progress_filters_effective_statuses_without_writing(self):
        endpoint = self.path + "/review/approvals"
        target = self.directory / "corrected_annotations.json"
        decisions = self.directory / "visual_qa_decisions.json"
        initial = self.client.get(endpoint).json()
        self.assertEqual(initial["summary"], {"pending": 2, "approved": 0, "needs_revision": 0, "rejected": 0})
        self.assertFalse(initial["annotation_available"])
        self.assertFalse(decisions.exists())

        review = {"imported_at": "2026-12-06T00:00:00Z", "images": {
            "street.jpg": {"width": 240, "height": 120, "boxes": [[2, .25, .25, .75, .75]]},
            "empty.jpg": {"width": 120, "height": 240, "boxes": []},
        }}
        target.write_text(json.dumps(review), encoding="utf-8")

        def decide(image, status):
            path = self.path + "/images/" + str(image) + "/approval"
            version = self.client.get(path).json()["version"]
            self.assertEqual(self.client.post(path, json={"status": status, "version": version}).status_code, 200)

        decide(0, "approved")
        decide(1, "needs_revision")
        before = target.read_bytes(), decisions.read_bytes(), self.label.read_bytes()
        result = self.client.get(endpoint, params={"status": "needs_revision", "q": " EMPTY ", "limit": 1}).json()
        self.assertEqual(result["summary"], {"pending": 0, "approved": 1, "needs_revision": 1, "rejected": 0})
        self.assertEqual((result["total"], result["count"], result["page_size"]), (2, 1, 1))
        self.assertEqual(result["images"], [{"id": 1, "name": "empty.jpg", "status": "needs_revision"}])
        self.assertEqual(self.client.get(endpoint, params={"status": "pending"}).json()["images"], [])
        self.assertEqual(self.client.get(endpoint, params={"offset": 1, "limit": 1}).json()["images"], result["images"])
        self.assertEqual((target.read_bytes(), decisions.read_bytes(), self.label.read_bytes()), before)

        decide(1, "rejected")
        self.assertEqual(self.client.get(endpoint, params={"status": "rejected"}).json()["count"], 1)
        (self.batch / "street.jpg").unlink()
        result = self.client.get(endpoint, params={"status": "pending"}).json()
        self.assertEqual(result["summary"], {"pending": 1, "approved": 0, "needs_revision": 0, "rejected": 1})
        self.assertEqual(result["images"], [{"id": 0, "name": "street.jpg", "status": "pending"}])
        review["imported_at"] = "2026-12-07T00:00:00Z"
        target.write_text(json.dumps(review), encoding="utf-8")
        self.assertEqual(self.client.get(endpoint).json()["summary"], initial["summary"])
        self.assertEqual(self.client.get(endpoint, params={"status": "in_review"}).status_code, 422)

    def test_visual_qa_decisions_are_per_image_and_do_not_change_annotations(self):
        path = self.path + "/images/"
        first = path + "0/approval"
        second = path + "1/approval"
        target = self.directory / "corrected_annotations.json"
        decisions = self.directory / "visual_qa_decisions.json"

        self.assertEqual(self.client.get(first).status_code, 409)
        box = [2, .25, .25, .75, .75]
        corrected = {"imported_at": "2026-12-06T00:00:00Z", "images": {
            "street.jpg": {"width": 240, "height": 120, "boxes": [box, box]},
            "empty.jpg": {"width": 120, "height": 240, "boxes": [[999, 0, 0, 1, 1]]},
        }}
        target.write_text(json.dumps(corrected), encoding="utf-8")
        before = target.read_bytes(), target.stat().st_mtime_ns, self.label.read_bytes()
        initial = self.client.get(first).json()
        failing = self.client.get(second).json()
        self.assertIsNone(initial["decision"])
        self.assertFalse(decisions.exists())
        self.assertEqual(initial["quality_status"], "WARNING")
        self.assertTrue(initial["can_approve"])
        self.assertEqual(failing["quality_status"], "FAIL")
        self.assertFalse(failing["can_approve"])

        approve = {"status": "approved", "note": "Reviewed visually", "version": initial["version"]}
        self.assertEqual(self.client.post(first, json=approve, headers={"origin": "https://other.example"}).status_code, 403)
        blocked = self.client.post(second, json={**approve, "version": failing["version"]})
        self.assertEqual(blocked.status_code, 409)
        self.assertFalse(decisions.exists())
        saved = self.client.post(first, json=approve).json()
        self.assertTrue(saved["decision"]["is_current"])
        self.assertEqual(saved["decision"]["note"], "Reviewed visually")
        self.assertEqual(self.client.get(first).json(), saved)
        self.assertIsNone(self.client.get(second).json()["decision"])
        self.assertEqual(self.client.post(first, json=approve).status_code, 409)

        revised = self.client.post(second, json={"status": "needs_revision", "note": "Fix class",
                                                 "version": failing["version"]}).json()
        self.assertEqual(revised["decision"]["status"], "needs_revision")
        refused = self.client.post(second, json={"status": "rejected", "note": "Wrong class",
                                                  "version": revised["version"]}).json()
        self.assertEqual(refused["decision"]["status"], "rejected")
        self.assertEqual(self.client.get(second).json(), refused)
        self.assertEqual(self.client.get(first).json(), saved)
        self.assertEqual((target.read_bytes(), target.stat().st_mtime_ns, self.label.read_bytes()), before)

        corrected["imported_at"] = "2026-12-07T00:00:00Z"
        target.write_text(json.dumps(corrected), encoding="utf-8")
        self.assertEqual(self.client.post(first, json={**approve, "version": saved["version"]}).status_code, 409)
        stale = self.client.get(first).json()
        self.assertFalse(stale["decision"]["is_current"])
        self.assertEqual(stale["decision"]["note"], "Reviewed visually")
        self.assertTrue(stale["can_approve"])
        self.assertNotEqual(stale["version"], saved["version"])

    def test_corrected_image_boxes_use_snapshot_pixels_without_writing_annotations(self):
        path = self.path + "/images/"
        target = self.directory / "corrected_annotations.json"
        self.assertEqual(self.client.get(path + "0/corrected").status_code, 404)

        review = {"images": {
            "street.jpg": {"width": 240, "height": 120, "boxes": [
                [2, .25, .25, .75, .75], [999, 0, 0, 1, 1], [2, 0, 0, 2, 1],
            ]},
            "empty.jpg": {"width": 120, "height": 240, "boxes": []},
        }}
        target.write_text(json.dumps(review), encoding="utf-8")
        before = target.read_bytes(), target.stat().st_mtime_ns, self.label.read_bytes()
        response = self.client.get(path + "0/corrected")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "name": "street.jpg", "width": 240, "height": 120, "invalid_bbox_count": 2,
            "detections": [{"line": 1, "project_id": 2, "class_name": "car", "bbox_xyxy": [60, 30, 180, 90]}],
        })
        empty = self.client.get(path + "1/corrected").json()
        self.assertEqual((empty["name"], empty["detections"], empty["invalid_bbox_count"]), ("empty.jpg", [], 0))
        self.assertEqual(self.client.get(path + "2/corrected").status_code, 404)
        self.assertEqual((target.read_bytes(), target.stat().st_mtime_ns, self.label.read_bytes()), before)

        review["images"]["street.jpg"]["width"] = 241
        del review["images"]["empty.jpg"]
        target.write_text(json.dumps(review), encoding="utf-8")
        self.assertEqual(self.client.get(path + "0/corrected").status_code, 422)
        self.assertEqual(self.client.get(path + "1/corrected").status_code, 404)
        target.write_bytes(b"{ invalid")
        self.assertEqual(self.client.get(path + "0/corrected").status_code, 422)

    def test_corrected_annotation_quality_is_read_only_and_reports_each_image(self):
        endpoint = self.path + "/review/quality"
        target = self.directory / "corrected_annotations.json"
        boxes = [2, 0.25, 0.25, 0.75, 0.75]
        snapshot = {
            "image_count": 2, "bbox_count": 1,
            "images": {"street.jpg": {"width": 240, "height": 120, "boxes": [boxes]},
                       "empty.jpg": {"width": 120, "height": 240, "boxes": []}},
        }

        def check_saved(expected):
            target.write_text(json.dumps(snapshot), encoding="utf-8")
            before = target.read_bytes(), target.stat().st_mtime_ns, self.label.read_bytes()
            response = self.client.get(endpoint)
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["status"], expected)
            self.assertEqual((target.read_bytes(), target.stat().st_mtime_ns, self.label.read_bytes()), before)
            return result

        result = check_saved("PASS")
        self.assertEqual(result["summary"]["images_passed"], 2)
        self.assertEqual(result["summary"]["bbox_checked"], 1)
        self.assertEqual(result["images"][1]["issues"], [])
        self.assertEqual(result["images"][1]["bbox_checked"], 0)

        snapshot["images"]["street.jpg"]["boxes"].append(boxes.copy())
        snapshot["bbox_count"] = 2
        result = check_saved("WARNING")
        self.assertEqual(result["summary"]["warning_count"], 1)
        self.assertEqual(result["images"][0]["issues"][0]["code"], "exact_duplicate")
        self.assertEqual(result["images"][0]["issues"][0]["box"], 2)

        snapshot["images"]["street.jpg"]["boxes"] += [
            [999, -1, .2, 2, .4], [2, .5, .4, .5, .3], [2, float("nan"), 0, 1, 1], [2, 0],
        ]
        snapshot["images"]["street.jpg"]["width"] = 241
        snapshot["images"]["extra.jpg"] = snapshot["images"].pop("empty.jpg")
        snapshot["bbox_count"] = 6
        (self.batch / "empty.jpg").unlink()
        result = check_saved("FAIL")
        images = {row["name"]: row for row in result["images"]}
        self.assertEqual(images["street.jpg"]["status"], "FAIL")
        self.assertEqual({row["code"] for row in images["street.jpg"]["issues"]}, {
            "image_size_mismatch", "exact_duplicate", "unknown_class", "box_outside_image",
            "invalid_box_size", "invalid_coordinates", "box_format",
        })
        self.assertEqual({row["code"] for row in images["empty.jpg"]["issues"]}, {
            "missing_image", "missing_annotation",
        })
        self.assertIsNone(images["extra.jpg"]["image_id"])
        self.assertEqual(images["extra.jpg"]["issues"][0]["code"], "unexpected_image")
        self.assertEqual(result["summary"]["images_failed"], 3)
        self.assertEqual(result["summary"]["warning_count"], 1)

    def test_corrected_annotation_quality_handles_missing_and_unreadable_file(self):
        endpoint = self.path + "/review/quality"
        self.assertEqual(self.client.get(endpoint).status_code, 404)
        target = self.directory / "corrected_annotations.json"
        target.write_bytes(b"{ broken")
        result = self.client.get(endpoint).json()
        self.assertEqual(result["status"], "FAIL")
        self.assertIsNone(result["summary"]["bbox_checked"])
        self.assertEqual(result["run_issues"][0]["code"], "unreadable_annotation")
        self.assertEqual(target.read_bytes(), b"{ broken")

    def test_review_api_waits_for_every_annotation_job(self):
        client = self.dashboard.client
        self.dashboard.update(self.run, cvat_task_id=102, cvat_status="ready",
                              cvat_destination=self.dashboard.destination())
        path = self.path + "/review/fetch"
        with patch.object(client, "configured", True), patch.object(client, "request") as request:
            with patch.object(client, "items", return_value=iter([{"state": "completed"}, {"state": "in progress"}])):
                response = self.client.post(path)
                self.assertEqual(response.status_code, 409)
                self.assertIn("1/2", response.json()["detail"])
                request.assert_not_called()
            self.assertIsNone(self.client.get(self.path + "/review").json()["annotation"])
            request.side_effect = [
                {"size": 2, "start_frame": 0, "frames": [
                    {"name": "empty.jpg", "width": 120, "height": 240},
                    {"name": "street.jpg", "width": 240, "height": 120},
                ]},
                {"tags": [], "tracks": [], "shapes": [
                    {"frame": 1, "label_id": 41, "type": "rectangle", "points": [60, 30, 180, 90]},
                ]},
            ]
            with patch.object(client, "items", side_effect=[
                [{"state": "completed"}, {"state": "completed"}],
                [{"id": 41, "name": "car"}],
                [{"state": "completed"}, {"state": "completed"}],
            ]) as items:
                self.assertTrue(self.client.get(self.path + "/review").json()["can_fetch"])
                result = self.client.post(path)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()["method"], "cvat")
                self.assertEqual(result.json()["bbox_count"], 1)
                self.assertEqual(items.call_count, 3)
            self.assertEqual([call.args for call in request.call_args_list],
                             [("GET", "/api/tasks/102/data/meta"), ("GET", "/api/tasks/102/annotations")])
        score = self.client.post(self.path + "/review/evaluate").json()["evaluation"]
        self.assertEqual((score["unchanged"], score["deleted"], score["added"]), (1, 0, 0))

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
            "total_images": 2, "micro": {"tp": 0, "precision": None}, "configuration": {"prediction_run": str(self.root)},
        }), encoding="utf-8")
        result = self.client.get(path).json()
        self.assertEqual(result["micro"]["tp"], 0)
        self.assertIsNone(result["micro"]["precision"])
        self.assertIsNone(result["prediction"])
        self.assertFalse(result["can_select_images"])
        self.assertEqual(self.client.get(path, params={"image_limit": 0}).status_code, 422)
        self.assertEqual(self.client.get(path, params={"image_limit": 3}).status_code, 422)
        self.assertEqual(self.client.get(path, params={"image_limit": 2}).json(), result)
        self.assertEqual(self.client.get(path, params={"image_limit": 1}).status_code, 409)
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

    def test_cvat_job_timing_is_report_specific_and_independent_of_annotation_time(self):
        root = self.dashboard.reports.root
        for name in ("benchmark", "benchmark_20261213-213333"):
            directory = root / name
            directory.mkdir(parents=True)
            (directory / "benchmark_summary.json").write_text('{"status": "pilot_only"}', encoding="utf-8")
            with (directory / "benchmark_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("arm", "images", *QUALITY, *RATES, *TIMES))
                writer.writeheader()
                writer.writerows({"arm": arm, "images": 10} for arm in ("manual", "ai_assisted"))
        source = "/api/reports/benchmark/benchmark_20261213-213333"
        event_file = root / "benchmark_20261213-213333" / "cvat_working_time_events.csv"
        events = ("arm,task_id,job_id,timestamp_utc,cvat_working_time_ms\n"
                  "manual,101,201,2026-12-06T06:00:00Z,100000\n"
                  "manual,101,201,2026-12-06T06:02:00Z,50000\n"
                  "ai_assisted,102,202,2026-12-06T07:00:00Z,22500\n")
        event_file.write_text(events, encoding="utf-8")
        result = self.client.get(source).json()
        self.assertEqual(result["cvat_job_timing"], {
            "manual_seconds": 150, "ai_assisted_seconds": 22.5, "reduction_pct": 85,
        })
        self.assertIsNone(result["timing"]["time_saved_pct"])
        self.assertIn("cvat-working-time", result["artifacts"])
        self.assertEqual(self.client.get(source + "/artifacts/cvat-working-time?download=true").status_code, 200)
        self.assertIsNone(self.client.get("/api/reports/benchmark/benchmark").json()["cvat_job_timing"])

        event_file.write_text(events + "manual,101,201,2026-12-06T06:00:00+00:00,100000\n", encoding="utf-8")
        response = self.client.get(source)
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["cvat_job_timing"])

    def test_report_catalog_keeps_history_and_defaults_to_latest_valid_baseline(self):
        root = self.dashboard.reports.root
        metrics = {
            "total_images": 100,
            "micro": {"ground_truth_boxes": 11, "predicted_boxes": 8, "tp": 7, "fp": 1, "fn": 4},
            "configuration": {"iou_threshold": 0.5, "inference": {
                "weights": r"D:\private\yolo26n.pt", "confidence_threshold": 0.25,
            }},
        }
        for report_id in ("evaluation", "evaluation_20261205-012159", "evaluation_20261206-122000",
                          "evaluation_20261207-000000", "evaluation_20261208-000000"):
            directory = root / report_id
            directory.mkdir(parents=True)
            artifact = directory / "baseline_metrics.json"
            artifact.write_text(json.dumps(metrics), encoding="utf-8")
            os.utime(artifact, (1_700_000_000, 1_700_000_000))
        (root / "evaluation_20261206-122000" / "baseline_metrics.json").write_text("{invalid", encoding="utf-8")
        (root / "evaluation_20261207-000000" / "per_image_metrics.csv").write_text("bad,header\n", encoding="utf-8")
        (root / "evaluation_20261208-000000" / "baseline_metrics.json").write_text(
            json.dumps({**metrics, "micro": {}}), encoding="utf-8")

        with patch("src.dashboard_reports.score_dataset") as score:
            reports = self.client.get("/api/reports").json()["evaluation"]
            self.assertEqual([report["id"] for report in reports], ["evaluation_20261205-012159", "evaluation"])
            latest, history = reports
            self.assertEqual(latest["reported_at"], "2026-12-05T01:21:59+07:00")
            self.assertEqual(latest["date_source"], "folder")
            self.assertEqual(history["date_source"], "file")
            self.assertEqual(latest["metadata"], {
                "model": "YOLO26n", "image_count": 100, "confidence": 0.25, "iou": 0.5,
                "confidence_profile": None, "thresholds": {},
            })
            self.assertEqual(self.client.get("/api/reports/evaluation/evaluation").status_code, 200)
            score.assert_not_called()


if __name__ == "__main__":
    unittest.main()
