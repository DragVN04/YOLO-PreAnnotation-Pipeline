import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.benchmark import read_initial
from scripts.summarize_pilot import timing_summary
from src.taxonomy_mapper import TaxonomyMapper


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.manifest = [{"order": str(index), "pair_id": "1", "arm": arm, "image": f"{index}.jpg", "gt_boxes": "5"}
                         for index, arm in enumerate(("manual", "ai_assisted"), 1)]
        self.entries = [{**row, "annotation_seconds": seconds, "review_seconds": "10"}
                        for row, seconds in zip(self.manifest, ("90", "40"), strict=True)]

    def test_speedup_and_time_per_object(self):
        timing = timing_summary(self.entries, self.manifest)
        self.assertEqual((timing["time_saved_pct"], timing["speed_up"]), (50, 2))
        self.assertEqual(timing["by_arm"]["manual"]["seconds_per_gt"], 20)
        self.assertEqual(timing["by_pair"][0]["ai_assisted"], 50)

    def test_missing_duplicate_simulated_and_invalid_data(self):
        timing = timing_summary([self.entries[0], {**self.entries[0], "notes": "SIMULATED"}], self.manifest)
        self.assertEqual(timing["missing_images"], ["2.jpg"])
        self.assertEqual(timing["synthetic_rows"], 1)
        self.assertIsNone(timing["time_saved_pct"])
        self.entries[1]["annotation_seconds"] = "NaN"
        self.assertEqual(timing_summary(self.entries, self.manifest)["malformed_rows"], 1)
        self.entries[1]["annotation_seconds"] = ""
        self.assertEqual(timing_summary(self.entries, self.manifest)["incomplete_rows"], 1)

    def test_zero_totals(self):
        for row in self.entries:
            row.update(annotation_seconds="0", review_seconds="0")
        timing = timing_summary(self.entries, self.manifest)
        self.assertIsNone(timing["time_saved_pct"])
        self.assertIsNone(timing["speed_up"])

    def test_initial_taxonomy_consistency(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "initial.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("data.yaml", "val: val.txt\nnames: {0: invalid}\n")
                archive.writestr("val.txt", "images/val/1.jpg\n")
            with self.assertRaisesRegex(ValueError, "taxonomy"):
                read_initial(path, ["1.jpg"], TaxonomyMapper())
