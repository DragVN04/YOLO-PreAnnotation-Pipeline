import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from scripts.taxonomy_report import check_local_weights, summarize_split, write_reports
from src.taxonomy_mapper import DEFAULT_CONFIG, MappingStatus, TaxonomyConfigError, TaxonomyMapper


class TaxonomyMapperTests(unittest.TestCase):
    def setUp(self):
        self.mapper = TaxonomyMapper()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    def assert_config_error(self, message):
        path = self.directory / "taxonomy.yaml"
        path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        with self.assertRaisesRegex(TaxonomyConfigError, message):
            TaxonomyMapper(path)

    def test_every_mapping_round_trips_from_bdd_and_coco(self):
        self.assertEqual(len(self.mapper.classes), 8)
        for row in self.config["classes"]:
            with self.subTest(row=row):
                project_id = row["project_id"]
                entry = self.mapper.project_to_sources(project_id)
                self.assertEqual(entry.bdd_name, row["bdd_name"])
                self.assertEqual(entry.model_id, row["model_id"])
                self.assertEqual(entry.model_name, row["model_name"])
                for result in (self.mapper.map_bdd(row["bdd_name"]),
                               self.mapper.map_coco(row["model_name"]),
                               self.mapper.map_coco(row["model_id"])):
                    self.assertEqual(result.status, MappingStatus.MAPPED)
                    self.assertEqual(result.project_id, project_id)
                    self.assertEqual(result.entry, entry)

    def test_coco_id_is_distinct_from_project_id(self):
        self.assertEqual(self.mapper.map_bdd("bus").project_id, 4)
        self.assertEqual(self.mapper.map_coco(5).project_id, 4)
        self.assertEqual(self.mapper.project_to_sources(7).model_id, 9)

    def test_bdd_out_of_scope_unknown_and_invalid(self):
        for name in ("rider", "traffic sign"):
            result = self.mapper.map_bdd(name)
            self.assertEqual(result.status, MappingStatus.OUT_OF_SCOPE)
            self.assertIsNone(result.project_id)
        self.assertEqual(self.mapper.map_bdd("unlisted").status, MappingStatus.UNKNOWN)
        for name in (None, False, 5, "", " person ", []):
            self.assertEqual(self.mapper.map_bdd(name).status, MappingStatus.INVALID)

    def test_coco_out_of_scope_unknown_and_invalid(self):
        for value in (4, "airplane", 11, "stop sign"):
            self.assertEqual(self.mapper.map_coco(value).status, MappingStatus.OUT_OF_SCOPE)
        for value in (80, "unlisted"):
            self.assertEqual(self.mapper.map_coco(value).status, MappingStatus.UNKNOWN)
        for value in (True, -1, 5.0, "", None, []):
            self.assertEqual(self.mapper.map_coco(value).status, MappingStatus.INVALID)

    def test_invalid_and_unknown_project_ids(self):
        with self.assertRaises(ValueError):
            self.mapper.project_to_sources(True)
        with self.assertRaises(KeyError):
            self.mapper.project_to_sources(99)

    def test_config_rejects_duplicate_project_id(self):
        self.config["classes"][1]["project_id"] = self.config["classes"][0]["project_id"]
        self.assert_config_error("Duplicate project_id")

    def test_config_rejects_duplicate_model_id(self):
        self.config["classes"][1]["model_id"] = self.config["classes"][0]["model_id"]
        self.assert_config_error("Duplicate model_id")

    def test_config_rejects_model_id_collision_with_out_of_scope(self):
        self.config["model_out_of_scope"][0] = "extra"
        self.assert_config_error("Duplicate model_id")

    def test_config_rejects_duplicate_yaml_key(self):
        path = self.directory / "duplicate.yaml"
        path.write_text("classes: []\nclasses: []\n", encoding="utf-8")
        with self.assertRaisesRegex(TaxonomyConfigError, "Duplicate YAML key"):
            TaxonomyMapper(path)

    def test_config_rejects_malformed_or_inconsistent_data(self):
        cases = (
            ("boolean ID", {"project_id": True}, "IDs must be"),
            ("padded name", {"bdd_name": " person "}, "names must be"),
            ("duplicate name", {"bdd_name": "bike"}, "Duplicate bdd_name"),
            ("ID not contiguous", {"project_id": 99}, "project_class_count"),
        )
        original = self.config["classes"][0].copy()
        for case, fields, error in cases:
            with self.subTest(case=case):
                self.config["classes"][0] = {**original, **fields}
                self.assert_config_error(error)
        self.config["classes"][0] = original
        self.config["out_of_scope"].append(original["bdd_name"])
        self.assert_config_error("cannot be mapped and out of scope")

    def test_config_rejects_invalid_ignore_policy(self):
        self.config["policy"]["person_evaluation_ignore_bdd_classes"] = ["person"]
        self.assert_config_error("ignore classes must be listed in out_of_scope")

    def test_validate_model_names_detects_mismatch_missing_and_extra_ids(self):
        names = dict(self.mapper.model_names)
        self.assertEqual(self.mapper.validate_model_names(names), [])
        self.assertEqual(self.mapper.validate_model_names([names[key] for key in sorted(names)]), [])
        names[5] = "unexpected"
        del names[4]
        names[80] = "extra"
        errors = self.mapper.validate_model_names(names)
        self.assertEqual(len(errors), 3)
        self.assertIn("Model ID 4", errors[0])
        self.assertIn("Model ID 5", errors[1])
        self.assertIn("Unexpected Model ID 80", errors[2])

    def test_local_weight_check_skips_absent_and_rejects_missing_paths(self):
        yolo = Mock()
        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=yolo)}):
            self.assertEqual(check_local_weights([], self.mapper)["status"], "SKIPPED_NO_LOCAL_WEIGHTS")
            result = check_local_weights([self.directory / "missing.pt"], self.mapper)
        self.assertEqual(result["status"], "ERROR")
        yolo.assert_not_called()

    def test_local_weight_check_reads_model_metadata_only(self):
        path = self.directory / "yolo26n.pt"
        path.touch()
        model = Mock(names=dict(self.mapper.model_names), task="detect")
        yolo = Mock(return_value=model)
        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=yolo)}), patch.dict("os.environ"):
            self.assertEqual(check_local_weights([path], self.mapper)["status"], "MATCH")
            model.names[5] = "unexpected"
            self.assertEqual(check_local_weights([path], self.mapper)["status"], "MISMATCH")
        yolo.assert_called_with(str(path.absolute()))
        self.assertEqual(model.mock_calls, [])

    def test_reports_count_box2d_only_and_preserve_input(self):
        annotation = self.directory / "train.json"
        records = [
            {
                "name": "present.jpg",
                "labels": [
                    {"category": "person", "box2d": {}},
                    {"category": "rider", "box2d": {}},
                    {"category": "traffic sign", "box2d": {}},
                    {"category": "unlisted", "box2d": {}},
                    {"category": [], "box2d": {}},
                    {"box2d": {}},
                    {"category": "person", "poly2d": []},
                ],
            },
            {"name": "absent.jpg", "labels": [{"category": "car", "box2d": {}}]},
            {"name": "no-labels.jpg"},
        ]
        original = json.dumps(records).encode("utf-8")
        annotation.write_bytes(original)
        summary = summarize_split(annotation, "train", self.mapper, {"present.jpg", "no-labels.jpg"})
        self.assertEqual(summary["records"], 3)
        self.assertEqual(summary["records_with_local_image"], 2)
        self.assertEqual(summary["bbox_total"], 7)
        self.assertEqual(summary["bbox_totals_by_status"], {
            "MAPPED": 2, "OUT_OF_SCOPE": 2, "UNKNOWN": 1, "INVALID": 2,
        })
        by_name = {row["bdd_name"]: row for row in summary["classes"]}
        self.assertTrue(by_name["rider"]["person_evaluation_ignore"])
        self.assertFalse(by_name["traffic sign"]["person_evaluation_ignore"])
        self.assertEqual(by_name["car"]["bbox_count"], 1)
        self.assertEqual(by_name["bike"]["bbox_count"], 0)
        self.assertEqual(annotation.read_bytes(), original)

        report_dir = self.directory / "report"
        report = {"splits": {"train": summary}}
        write_reports(report, report_dir)
        self.assertEqual(json.loads((report_dir / "mapping_report.json").read_text(encoding="utf-8")), report)
        with (report_dir / "mapping_report.csv").open(encoding="utf-8", newline="") as file:
            csv_rows = list(csv.DictReader(file))
        self.assertEqual(sum(int(row["bbox_count"]) for row in csv_rows), 7)
        rider = next(row for row in csv_rows if row["bdd_name"] == "rider")
        self.assertEqual(rider["project_id"], "")
        self.assertEqual(rider["person_evaluation_ignore"], "True")

    def test_rejects_invalid_or_truncated_label_json(self):
        path = self.directory / "bad.json"
        for contents in ('{"item": {"name": "a.jpg"}}', '[{"name": "a.jpg"}'):
            with self.subTest(contents=contents):
                path.write_text(contents, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "bad.json"):
                    summarize_split(path, "train", self.mapper, set())


if __name__ == "__main__":
    unittest.main()
