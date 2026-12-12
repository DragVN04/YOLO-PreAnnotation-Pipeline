import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from PIL import Image

from src.batch_manager import chunked, load_processing, run_batches
from src.dashboard_runs import RunFiles
from src.dataset_selector import DatasetSource, inventory, select_entries
from src.taxonomy_mapper import TaxonomyMapper


class BatchManagerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.run = self.root / "run"
        self.run.mkdir()
        self.settings = load_processing(Path(__file__).resolve().parents[1])
        self.mapper = TaxonomyMapper()
        self.stop = Event()
        self.log = StringIO()
        self.calls = []
        self.policies = []

    def plan(self, corrupted=False):
        for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"):
            Image.new("RGB", (16, 12)).save(self.source / name)
        if corrupted:
            (self.source / "c.jpg").write_bytes(b"not an image")
        entries = inventory(DatasetSource("Local", self.source, "local"))
        return {"archive": False, "source_path": str(self.source), "weights": "local.pt", "available": len(entries),
                "images": select_entries(entries, len(entries), "first", None),
                "processing": {"chunk_size": 2, "batch_size": 1, "imgsz": 640, "device": "cpu",
                               "confidence": {"mode": "per_class", "global_threshold": 0.1, "per_class": {"car": 0.6}}}}

    def engine(self, weights, mapper, *, policy, **kwargs):
        self.policies.append(policy)
        calls = self.calls

        class Engine:
            weights_sha256 = "test-checkpoint"

            def predict(self, images, stage):
                calls.append([image.name for image in images])
                if any(image.name == "d.jpg" for image in images) and kwargs["conf"] == 0.2:
                    raise RuntimeError("out of memory")
                (stage / "labels").mkdir()
                with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(("image", "label_file", "label_line", "project_id", "confidence"))
                    for image in images:
                        label = "labels/" + image.stem + ".txt"
                        (stage / label).write_text("2 0.5 0.5 0.5 0.5\n", encoding="utf-8")
                        writer.writerow((image.name, label, 1, 2, 0.75))
                return {"weights_sha256": self.weights_sha256, "images_processed": len(images),
                        "images_with_predictions": len(images), "images_without_predictions": 0,
                        "total_predictions": len(images), "wall_time_seconds": 0.1,
                        "classes": [{"project_id": 2, "bdd_name": "car", "predictions": len(images)}]}

        return Engine()

    def run_plan(self, plan, report):
        return run_batches(self.run, plan, self.mapper, self.settings, self.stop, report, self.log, self.engine)

    def test_resume_does_not_repeat_completed_chunk_and_retains_partial_output(self):
        self.assertEqual(list(chunked(list(range(5)), 2)), [[0, 1], [2, 3], [4]])
        plan = self.plan(corrupted=True)
        recorded = []

        def stop_after_first(state):
            recorded.append(state)
            if state["chunks_completed"] == 1:
                self.stop.set()

        self.assertIsNone(self.run_plan(plan, stop_after_first))
        self.assertEqual(self.calls, [["a.jpg", "b.jpg"]])
        self.assertEqual([state["processed"] for state in recorded], [0, 2])
        self.stop.clear()
        final = self.run_plan(plan, recorded.append)
        self.assertEqual(final["status"], "partial")
        self.assertEqual(self.calls, [["a.jpg", "b.jpg"], ["d.jpg"], ["e.jpg"]])
        self.assertEqual(len(self.policies), 2)
        self.assertEqual(self.policies[-1].threshold(2), 0.6)
        self.assertEqual((final["progress"]["processed"], final["progress"]["failed"], final["progress"]["remaining"]), (4, 1, 0))
        self.assertEqual(final["summary"]["total_predictions"], 4)
        files = RunFiles(self.run, self.mapper)
        self.assertEqual(files.names, ["a.jpg", "b.jpg", "d.jpg", "e.jpg"])
        self.assertEqual(files.detections("e.jpg")["detections"][0]["confidence"], 0.75)
        self.assertEqual(len((self.run / "prelabels/predictions.csv").read_text().splitlines()), 5)
        self.assertEqual(self.run_plan(plan, recorded.append), final)
        self.assertEqual(len(self.calls), 3)

    def test_fatal_chunk_keeps_completed_labels_and_counts_unprocessed(self):
        plan = self.plan()
        plan["processing"]["confidence"]["global_threshold"] = 0.2
        final = self.run_plan(plan, lambda state: None)
        self.assertEqual(final["status"], "partial")
        self.assertIn("VRAM", final["error"])
        self.assertEqual((final["progress"]["processed"], final["progress"]["failed"], final["progress"]["remaining"]), (2, 2, 1))
        self.assertEqual(RunFiles(self.run, self.mapper).names, ["a.jpg", "b.jpg"])
        self.assertEqual(len(self.policies), 1)

    def test_all_corrupted_images_fail_without_loading_the_model(self):
        plan = self.plan(corrupted=True)
        plan["images"] = [plan["images"][2]]
        final = self.run_plan(plan, lambda state: None)
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["progress"]["failed"], 1)
        self.assertIsNone(final["summary"])
        self.assertEqual(self.policies, [])
        self.assertFalse((self.run / "prelabels").exists())
