import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.summarize_pilot import read_cvat_boxes, timing_summary
from src.taxonomy_mapper import TaxonomyMapper


class SummarizePilotTests(unittest.TestCase):
    def setUp(self):
        self.manifest = [{"order": str(i), "pair_id": "1", "arm": arm, "image": f"{i}.jpg"}
                         for i, arm in enumerate(("manual", "ai_assisted"), 1)]
        self.log = [{**row, "annotation_seconds": seconds, "review_seconds": "10", "added_boxes": "",
                     "deleted_boxes": "", "adjusted_boxes": "", "relabelled_boxes": ""}
                    for row, seconds in zip(self.manifest, ("90", "40"), strict=True)]

    def test_measured_times_include_review(self):
        timing = timing_summary(self.log, self.manifest)
        self.assertEqual(timing["time_saved_pct"], 50)

    def test_synthetic_shifted_rows_do_not_yield_savings(self):
        self.log[0]["relabelled_boxes"] = "SYNTHETIC ESTIMATE - NOT MEASURED"
        timing = timing_summary(self.log, self.manifest)
        self.assertEqual((timing["synthetic_rows"], timing["malformed_rows"]), (1, 1))
        self.assertIsNone(timing["time_saved_pct"])

    def test_cvat_nested_names_and_empty_frames(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "annotations.xml"
            path.write_text('<annotations><image name="images/val/a.jpg" width="100" height="80">'
                            '<box label="car" xtl="10" ytl="8" xbr="90" ybr="72"/></image>'
                            '<image name="b.jpg" width="100" height="80"/></annotations>', encoding="utf-8")
            boxes = read_cvat_boxes(path, {"a.jpg": (100, 80), "b.jpg": (100, 80)}, TaxonomyMapper())
            self.assertEqual(boxes["a.jpg"][0].xyxy, (0.1, 0.1, 0.9, 0.9))
            self.assertEqual(boxes["b.jpg"], [])
