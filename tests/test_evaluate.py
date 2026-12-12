import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.evaluate import evaluate, score_dataset
from scripts.prepare_gt import normalize_box, prepare_ground_truth, read_annotations
from src.dashboard_reports import Reports
from src.evaluation_io import Box, read_yolo_labels, write_json
from src.evaluation_metrics import analyze_errors, average_precision_50, intersection_over_union, match_image
from src.taxonomy_mapper import TaxonomyMapper


FULL = (0.0, 0.0, 1.0, 1.0)


class MatchingTests(unittest.TestCase):
    def test_iou_identical(self):
        self.assertEqual(intersection_over_union(FULL, FULL), 1)

    def test_iou_disjoint(self):
        self.assertEqual(intersection_over_union((0, 0, 0.25, 1), (0.5, 0, 1, 1)), 0)

    def test_iou_partially_overlapping(self):
        self.assertAlmostEqual(intersection_over_union((0, 0, 0.5, 1), (0.25, 0, 0.75, 1)), 1 / 3)

    def test_same_class_at_threshold(self):
        match = match_image([Box(2, (0, 0, 0.5, 1), 0.9)], [Box(2, FULL)], 0.5)
        self.assertEqual(len(match.true_positives), 1)
        self.assertEqual(match.true_positives[0].iou, 0.5)
        self.assertEqual(match.false_positives, [])
        self.assertEqual(match.false_negatives, [])

    def test_wrong_class_is_one_diagnostic_but_both_fp_and_fn(self):
        prediction, target = [Box(0, FULL, 0.9)], [Box(2, FULL)]
        match = match_image(prediction, target, 0.5)
        self.assertEqual(match.true_positives, [])
        self.assertEqual(match.false_positives, [0])
        self.assertEqual(match.false_negatives, [0])
        self.assertEqual([item["type"] for item in analyze_errors(prediction, target, match, 0.5)],
                         ["classification_error"])

    def test_duplicate_is_fp_and_higher_score_wins(self):
        prediction = [Box(2, FULL, 0.5), Box(2, (0, 0, 0.75, 1), 0.9)]
        target = [Box(2, FULL)]
        match = match_image(prediction, target, 0.5)
        self.assertEqual(match.true_positives[0].prediction, 1)
        self.assertEqual(match.false_positives, [0])
        self.assertEqual(analyze_errors(prediction, target, match, 0.5)[0]["type"], "duplicate_detection")

    def test_falls_back_to_best_remaining_same_class_gt(self):
        prediction = [Box(2, FULL, 0.9), Box(2, FULL, 0.8)]
        target = [Box(2, FULL), Box(2, (0, 0, 0.75, 1))]
        match = match_image(prediction, target, 0.5)
        self.assertEqual([item.ground_truth for item in match.true_positives], [0, 1])

    def test_localization_pairs_only_one_fp_to_a_gt(self):
        prediction = [Box(2, (0, 0, 0.25, 1), 0.8), Box(2, (0, 0, 0.2, 1), 0.9)]
        target = [Box(2, FULL)]
        match = match_image(prediction, target, 0.5)
        errors = analyze_errors(prediction, target, match, 0.5)
        self.assertEqual([(row["type"], row["prediction_index"]) for row in errors],
                         [("localization_error", 2), ("false_detection", 1)])

    def test_empty_prediction_reports_missing_object(self):
        target = [Box(2, FULL)]
        match = match_image([], target, 0.5)
        self.assertEqual(match.false_negatives, [0])
        self.assertEqual(analyze_errors([], target, match, 0.5)[0]["type"], "missing_object")

    def test_empty_ground_truth_reports_false_detection(self):
        prediction = [Box(2, FULL, 0.9)]
        match = match_image(prediction, [], 0.5)
        self.assertEqual(match.false_positives, [0])
        self.assertEqual(analyze_errors(prediction, [], match, 0.5)[0]["type"], "false_detection")


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.mapper = TaxonomyMapper()

    def test_empty_data_and_absent_classes_have_defined_conventions(self):
        overall, rows, _, errors = score_dataset({"a.jpg": []}, {"a.jpg": []}, self.mapper, 0.5, True)
        self.assertEqual(overall["total_images"], 1)
        self.assertEqual(overall["micro"]["precision"], 0)
        self.assertEqual(overall["micro"]["recall"], 0)
        self.assertEqual(overall["micro"]["f1"], 0)
        self.assertIsNone(overall["micro"]["mean_tp_iou"])
        self.assertIsNone(overall["macro"]["f1"])
        self.assertIsNone(overall["map50"])
        self.assertTrue(all(row["ap50"] is None for row in rows))
        self.assertEqual(errors["total_errors"], 0)

    def test_ap_interpolation_and_empty_cases(self):
        self.assertAlmostEqual(average_precision_50([(0.5, True), (0.9, False)], 1), 0.5)
        self.assertAlmostEqual(average_precision_50([(0.9, True)], 2), 51 / 101)
        self.assertEqual(average_precision_50([], 1), 0)
        self.assertIsNone(average_precision_50([(0.5, False)], 0))

    def test_ap_remains_at_point_five_and_excludes_gt_absent_class(self):
        pred = {"a.jpg": [Box(2, (0, 0, 0.5, 1), 0.8), Box(5, FULL, 0.9)], "b.jpg": []}
        gt = {"a.jpg": [Box(2, FULL)], "b.jpg": [Box(0, FULL)]}
        overall, rows, _, _ = score_dataset(pred, gt, self.mapper, 0.75, True)
        self.assertEqual(overall["micro"]["tp"], 0)
        self.assertEqual(overall["micro"]["fp"], 2)
        self.assertEqual(rows[0]["ap50"], 0)
        self.assertEqual(rows[2]["ap50"], 1)
        self.assertIsNone(rows[5]["ap50"])
        self.assertEqual(overall["map50"], 0.5)

    def test_missing_confidence_disables_ap(self):
        overall, rows, _, _ = score_dataset({"a.jpg": [Box(2, FULL)]}, {"a.jpg": [Box(2, FULL)]},
                                            self.mapper, 0.5, False)
        self.assertEqual(overall["micro"]["tp"], 1)
        self.assertIsNone(overall["map50"])
        self.assertIsNone(rows[2]["ap50"])


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source, self.pred = self.root / "images", self.root / "pred"
        self.gt, self.output = self.root / "gt", self.root / "evaluation"
        self.annotations = self.root / "val.json"
        self.mapper = TaxonomyMapper()
        self.source.mkdir()
        (self.pred / "labels").mkdir(parents=True)
        for stem in ("a", "b"):
            Image.new("RGB", (80, 40)).save(self.source / f"{stem}.jpg")
        (self.pred / "labels" / "a.txt").write_text("2 0.5 0.5 1 1\n", encoding="utf-8")
        (self.pred / "labels" / "b.txt").touch()
        write_json(self.pred / "inference_summary.json", {
            "source": str(self.source), "taxonomy_version": self.mapper.metadata["taxonomy_version"],
            "images_processed": 2, "images_with_predictions": 1, "images_without_predictions": 1,
            "total_predictions": 1,
            "classes": [{"project_id": entry.project_id, "bdd_name": entry.bdd_name, "model_name": entry.model_name,
                         "predictions": int(entry.bdd_name == "car")} for entry in self.mapper.classes],
        })
        self.scores = self.pred / "predictions.csv"
        self.scores.write_text("image,label_file,label_line,project_id,confidence\na.jpg,labels/a.txt,1,2,0.8\n",
                               encoding="utf-8")
        self.annotations.write_text(json.dumps([
            {"name": "a.jpg", "labels": [{"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 80, "y2": 40}}]},
            {"name": "b.jpg", "labels": [{"category": "rider"}]},
        ]), encoding="utf-8")

    def prepare(self):
        return prepare_ground_truth(self.pred, self.annotations, self.gt, self.mapper, expected_count=2)

    def test_pipeline_uses_real_dimensions_and_preserves_valid_empty_label(self):
        summary = self.prepare()
        self.assertEqual(summary["images_without_ground_truth_boxes"], 1)
        self.assertEqual(summary["images"][0]["width"], 80)
        self.assertEqual((self.gt / "labels" / "a.txt").read_text(), "2 0.5 0.5 1 1\n")
        self.assertEqual((self.gt / "labels" / "b.txt").read_text(), "")
        result = evaluate(self.pred, self.gt, self.output, self.mapper)
        self.assertEqual(result["micro"]["tp"], 1)
        self.assertEqual(result["map50"], 1)
        with (self.output / "per_image_metrics.csv").open(newline="") as handle:
            self.assertEqual([row["image"] for row in csv.DictReader(handle)], ["a.jpg", "b.jpg"])

    def test_baseline_subset_rescores_boxes_and_ap_for_the_selected_images(self):
        label = {"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 80, "y2": 40}}
        self.annotations.write_text(json.dumps([
            {"name": "b.jpg", "labels": [label]}, {"name": "a.jpg", "labels": [label]},
        ]), encoding="utf-8")
        self.prepare()
        baseline = evaluate(self.pred, self.gt, self.output, self.mapper)
        baseline["configuration"].update(prediction_run="outputs/pred", ground_truth_dir="outputs/gt")
        metrics_path = self.output / "baseline_metrics.json"
        write_json(metrics_path, baseline)
        saved = metrics_path.read_bytes()
        reports = Reports(self.root)
        original = reports.read("evaluation", "evaluation")
        self.assertTrue(original["can_select_images"])
        self.assertEqual(original["micro"]["recall"], 0.5)
        subset = reports.score_evaluation_subset(original, reports.evaluation_inputs(original), 1, self.mapper)
        self.assertEqual((subset["total_images"], subset["cohort_size"]), (1, 2))
        self.assertEqual([row["image"] for row in subset["images"]], ["a.jpg"])
        self.assertEqual(subset["micro"]["recall"], 1)
        self.assertEqual(subset["map50"], 1)
        car = next(row for row in subset["classes"] if row["class_name"] == "car")
        self.assertEqual(car["ground_truth_boxes"], 1)
        self.assertEqual(subset["artifacts"], [])
        self.assertEqual(metrics_path.read_bytes(), saved)

    def test_missing_prediction_and_gt_files_fail_evaluation(self):
        self.prepare()
        for directory in (self.pred, self.gt):
            path = directory / "labels" / "b.txt"
            path.unlink()
            with self.subTest(directory=directory), self.assertRaisesRegex(ValueError, r"missing .*b\.txt"):
                evaluate(self.pred, self.gt, self.output, self.mapper)
            path.touch()
        self.assertFalse(self.output.exists())

    def test_missing_annotation_record_and_missing_labels_are_distinct(self):
        self.annotations.write_text('[{"name":"a.jpg"}, {"name":"c.jpg","labels":[]}]', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"missing annotation records \(1\): b\.jpg .*arrays \(1\): a\.jpg"):
            self.prepare()
        self.assertFalse(self.gt.exists())
        self.assertEqual(read_annotations(self.annotations, {"c.jpg"}), {"c.jpg": []})

    def test_missing_annotation_file_fails(self):
        self.annotations.unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()

    def test_partial_confidence_file_fails(self):
        self.scores.write_text("image,label_file,label_line,project_id,confidence\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing confidence"):
            self.prepare()

    def test_no_confidence_artifact_is_explicit_in_reports(self):
        self.scores.unlink()
        with self.assertLogs("src.evaluation_io", level="WARNING"):
            self.prepare()
            result = evaluate(self.pred, self.gt, self.output, self.mapper)
        self.assertEqual(result["configuration"]["ap50_unavailable_reason"], "predictions.csv is missing")
        self.assertIsNone(result["map50"])

    def test_invalid_box_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid box2d"):
            normalize_box({"x1": 10, "y1": 10, "x2": 9, "y2": 20}, 80, 40)
        label = self.pred / "labels" / "a.txt"
        label.write_text("8 0.5 0.5 1 1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown project class ID"):
            read_yolo_labels(label, set(range(8)))


if __name__ == "__main__":
    unittest.main()
