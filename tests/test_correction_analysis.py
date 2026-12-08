import unittest

from src.correction_analysis import compare_boxes, edit_rates
from src.evaluation_io import Box


class CorrectionTests(unittest.TestCase):
    def test_unique_edits_and_rates(self):
        initial = [Box(2, (0.1, 0.1, 0.3, 0.3)), Box(2, (0.4, 0.4, 0.6, 0.6)), Box(2, (0.7, 0.7, 1, 1))]
        final = [Box(2, (0.101, 0.1, 0.3, 0.3)), Box(6, (0.42, 0.42, 0.6, 0.6)), Box(0, (0, 0, 0.07, 0.07))]
        counts, _ = compare_boxes(initial, final, (100, 100))
        self.assertEqual((counts["unchanged"], counts["adjusted_and_relabelled"], counts["deleted"], counts["added"]),
                         (1, 1, 1, 1))
        rates = edit_rates(counts)
        self.assertAlmostEqual(rates["acceptance_rate_pct"], 100 / 3)
        self.assertAlmostEqual(rates["correction_rate_pct"], 200 / 3)
        self.assertAlmostEqual(rates["addition_rate_pct"], 100 / 3)

    def test_duplicate_is_not_matched_twice(self):
        box = Box(2, (0, 0, 1, 1))
        counts, _ = compare_boxes([box, box], [box], (100, 100))
        self.assertEqual((counts["unchanged"], counts["deleted"]), (1, 1))

    def test_empty_annotations(self):
        counts, events = compare_boxes([], [], (100, 100))
        self.assertEqual(events, [])
        self.assertTrue(all(rate is None for rate in edit_rates(counts).values()))
