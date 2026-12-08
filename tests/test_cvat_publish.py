import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import requests
import yaml

from src.cvat_publish import CVATClient, YOLO_FORMAT


class CVATPublishTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        images = self.root / "images"
        images.mkdir()
        (images / "pilot.jpg").write_bytes(b"test image")
        (self.root / "prelabels/labels").mkdir(parents=True)
        (self.root / "prelabels/images.txt").write_text("pilot.jpg\n", encoding="utf-8")
        (self.root / "prelabels/labels/pilot.txt").write_bytes(b"2 0.5 0.5 0.2 0.3\n")
        self.record = {"name": "Pilot", "id": "demo"}
        self.client = CVATClient("https://app.cvat.ai", "example", poll_interval=0)
        self.addCleanup(self.client.session.close)

    def test_retry_resumes_accepted_import_and_opens_annotation_job(self):
        sent = []
        statuses = []

        def update(**fields):
            self.record.update(fields)
            if "cvat_status" in fields:
                statuses.append(fields["cvat_status"])

        def request(method, path, **kwargs):
            if (method, path) == ("POST", "/api/tasks"):
                sent.append("task")
                self.assertEqual(len(kwargs["json"]["labels"]), 8)
                return {"id": 91}
            if (method, path) == ("POST", "/api/tasks/91/data/"):
                sent.append("data")
                name, file, content_type = kwargs["files"]["client_files[0]"]
                self.assertEqual((name, content_type), ("images.zip", "application/zip"))
                with ZipFile(file) as archive:
                    self.assertEqual(archive.namelist(), ["images/val/pilot.jpg"])
                    self.assertEqual(archive.read("images/val/pilot.jpg"), b"test image")
                return {"rq_id": "create:task-91"}
            if (method, path) == ("POST", "/api/tasks/91/annotations/"):
                sent.append("annotations")
                self.assertEqual(kwargs["params"]["format"], YOLO_FORMAT)
                with ZipFile(kwargs["files"]["annotation_file"][1]) as archive:
                    self.assertEqual(archive.testzip(), None)
                    self.assertEqual(yaml.safe_load(archive.read("data.yaml"))["names"][2], "car")
                    self.assertEqual(archive.read("val.txt"), b"images/val/pilot.jpg\n")
                    self.assertEqual(archive.read("labels/val/pilot.txt"), b"2 0.5 0.5 0.2 0.3\n")
                raise requests.Timeout("Simulated response lost after import started")
            if path == "/api/tasks/91":
                return {"data": 15 if "data" in sent else None}
            if path == "/api/tasks/91/data/meta":
                self.assertIn("data", sent)
                return {"size": 1}
            if path == "/api/requests":
                if kwargs["params"]["action"] == "import" and "annotations" in sent:
                    self.assertEqual(kwargs["params"]["subresource"], "annotations")
                    return {"results": [{"id": "import:task-91", "status": "started"}]}
                return {"results": []}
            if path.startswith("/api/requests/"):
                return {"status": "finished"}
            if path == "/api/jobs":
                self.assertEqual(kwargs["params"]["task_id"], 91)
                return {"count": 1, "results": [{"id": 12}]}
            self.assertEqual((method, path), ("GET", "/api/tasks"))
            return {"results": []}

        with patch.object(self.client, "request", side_effect=request):
            with self.assertRaises(requests.Timeout):
                self.client.publish(dict(self.record), self.root, update)
            self.assertNotIn("cvat_url", self.record)
            self.client.publish(dict(self.record), self.root, update)

        self.assertEqual(sent, ["task", "data", "annotations"])
        self.assertEqual(statuses, ["uploading", "importing", "uploading", "importing", "ready"])
        self.assertEqual(self.record["cvat_url"], "https://app.cvat.ai/tasks/91/jobs/12")
