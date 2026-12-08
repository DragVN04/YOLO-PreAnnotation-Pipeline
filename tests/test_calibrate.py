import unittest

from scripts.calibrate import PredictionRun, verify_filtering
from src.calibration import (CostWeights, choices, class_choices, compare_predictions, cost_reduction,
                             evaluate_boxes, filter_predictions)
from src.calibration_cohorts import require_disjoint, require_distinct_content
from src.confidence import ConfidencePolicy, float32, parse_policy
from src.evaluation_io import Box
from src.taxonomy_mapper import TaxonomyMapper


XYXY = (0.0, 0.0, 1.0, 1.0)


def box(score: float | None, project_id: int = 2) -> Box:
    return Box(project_id, XYXY, score)


class FilteringTests(unittest.TestCase):
    def test_below_at_and_above_threshold(self):
        boxes = [box(0.24), box(0.25), box(0.26)]
        self.assertEqual(filter_predictions({"a.jpg": boxes}, ConfidencePolicy(0.25)), {"a.jpg": boxes[2:]})

    def test_float32_boundary_matches_ultralytics_strict_operator(self):
        policy = ConfidencePolicy(0.1)
        self.assertFalse(policy.accepts(2, float32(0.1)))
        self.assertTrue(policy.accepts(2, float32(0.10001)))

    def test_per_class_and_global_fallback(self):
        boxes = [box(0.55, 2), box(0.65, 2), box(0.35, 0), box(0.45, 0)]
        policy = parse_policy({"mode": "per_class", "global_threshold": 0.4, "per_class": {"car": 0.6}}, TaxonomyMapper())
        self.assertEqual(filter_predictions({"a.jpg": boxes}, policy), {"a.jpg": [boxes[1], boxes[3]]})

    def test_empty_prediction_preserves_image(self):
        self.assertEqual(filter_predictions({"a.jpg": []}, ConfidencePolicy(0.5)), {"a.jpg": []})

    def test_missing_or_invalid_confidence(self):
        for value in (None, float("nan"), float("inf"), -0.1, 1.1, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "a.jpg.*confidence"):
                filter_predictions({"a.jpg": [box(value)]}, ConfidencePolicy(0.5))

    def test_comparison_checks_class_not_just_counts(self):
        result = compare_predictions({"a.jpg": [box(0.7, 2)]}, {"a.jpg": [box(0.7, 7)]})
        self.assertFalse(result["consistent"])
        self.assertEqual(result["different_images"], ["a.jpg"])

    def test_offline_filtering_rejects_binding_detection_limit(self):
        summary = {"confidence_export": "unrounded", "confidence_threshold": 0.05,
                   "postprocess": {"fp16": False, "max_det": 1, "agnostic_nms": False,
                                   "head_agnostic_nms": False, "end2end": False}}
        with self.assertRaisesRegex(ValueError, "max_det"):
            verify_filtering(PredictionRun({"a.jpg": [box(0.7)]}, summary))


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.weights = CostWeights(add=1.0, delete=0.3)

    def test_cost_and_zero_baseline(self):
        self.assertEqual(self.weights.cost(fn=3, fp=4), 4.2)
        self.assertIsNone(cost_reduction(0, 4.2))
        self.assertEqual(cost_reduction(10, 7), 30)
        with self.assertRaises(ValueError):
            CostWeights(-1, 1)

    def test_classification_error_counts_one_fp_and_fn_without_extra_penalty(self):
        overall, _ = evaluate_boxes({"a.jpg": [box(0.7, 2)]}, {"a.jpg": [box(None, 7)]},
                                    TaxonomyMapper(), 0.5, self.weights)
        self.assertEqual((overall["tp"], overall["fp"], overall["fn"]), (0, 1, 1))
        self.assertEqual(overall["correction_cost"], 1.3)

    def test_best_f1_and_best_cost_may_differ(self):
        low = {"threshold": 0.1, "correction_cost": 10, "recall": 0.9, "precision": 0.5, "f1": 0.64, "predicted_boxes": 30}
        high = {"threshold": 0.5, "correction_cost": 13, "recall": 0.7, "precision": 0.9, "f1": 0.79, "predicted_boxes": 10}
        selected = choices([high, low])
        self.assertEqual(selected["best_cost"], low)
        self.assertEqual(selected["best_f1"], high)
        self.assertEqual(selected["best_recall"], low)
        self.assertEqual(selected["best_precision"], high)

    def test_cost_tie_prefers_recall_and_then_lower_threshold(self):
        base = {"correction_cost": 2, "precision": 0.5, "f1": 0.4, "predicted_boxes": 4, "recall": 0.4}
        low = {**base, "threshold": 0.1}
        high = {**base, "threshold": 0.5}
        self.assertEqual(choices([high, low])["best_cost"], low)
        high["recall"] = 0.6
        self.assertEqual(choices([low, high])["best_cost"], high)

    def test_unsupported_classes_use_global_threshold(self):
        mapper = TaxonomyMapper()
        rows = []
        for threshold in (0.1, 0.25):
            _, classes = evaluate_boxes({"a.jpg": [box(0.7)]}, {"a.jpg": [box(None)]}, mapper, 0.5, self.weights)
            rows.extend({"threshold": threshold, **entry} for entry in classes)
        policy, per_class = class_choices(rows, mapper, 0.25, 1)
        self.assertEqual(policy.threshold(2), 0.1)
        self.assertEqual(policy.threshold(5), 0.25)
        self.assertIsNone(per_class[5]["best_f1"])

    def test_empty_corpus_counts_and_no_precision_winner(self):
        metrics, _ = evaluate_boxes({"a.jpg": []}, {"a.jpg": []}, TaxonomyMapper(), 0.5, self.weights)
        self.assertEqual(metrics["correction_cost"], 0)
        self.assertEqual(metrics["f1"], 0)
        self.assertIsNone(choices([{"threshold": 0.25, **metrics}])["best_precision"])


class CohortTests(unittest.TestCase):
    def test_same_id_with_different_case_or_extension_is_an_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            require_disjoint(["a.JPG"], ["A.png"])
        require_disjoint(["a.jpg"], ["b.jpg"])

    def test_same_content_with_different_name_is_an_overlap(self):
        with self.assertRaisesRegex(ValueError, "duplicate calibration content"):
            require_distinct_content({"a.jpg": "hash"}, {"b.jpg": "hash"})
        require_distinct_content({"a.jpg": "hash-a"}, {"b.jpg": "hash-b"})


if __name__ == "__main__":
    unittest.main()
