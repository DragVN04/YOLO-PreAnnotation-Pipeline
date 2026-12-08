import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.prepare_pilot import Candidate, allocate_pairs, eligible_images, select_pairs, write_assisted_dataset
from src.confidence import ConfidencePolicy
from src.evaluation_io import Box
from src.taxonomy_mapper import TaxonomyMapper


def candidate(name: str, light: str, boxes: int) -> Candidate:
    return Candidate(name, light, "city street", "clear", boxes, 2, (boxes,))


class PilotTests(unittest.TestCase):
    def test_calibration_and_reviewed_images_and_content_aliases_are_excluded(self):
        hashes = {"A.jpg": "a", "B.jpg": "b", "C.jpg": "c", "D.jpg": "calibration-copy",
                  "E.jpg": "b", "F.jpg": "c"}
        self.assertEqual(eligible_images(hashes, {"a.JPG": "old-a", "cal.jpg": "calibration-copy"}, {"b.jpg"}),
                         {"C.jpg": "c"})

    def test_pairs_share_lighting_and_nearby_box_counts(self):
        candidates = [candidate("a.jpg", "daytime", 5), candidate("b.jpg", "daytime", 6),
                      candidate("c.jpg", "daytime", 21), candidate("d.jpg", "daytime", 20),
                      candidate("e.jpg", "night", 6), candidate("f.jpg", "night", 7)]
        pairs = select_pairs(candidates, 3, Random(42))
        self.assertEqual(pairs, select_pairs(list(reversed(candidates)), 3, Random(42)))
        self.assertEqual(len({entry.image for pair in pairs for entry in pair}), 6)
        for first, second in pairs:
            self.assertEqual(first.time_of_day, second.time_of_day)
            self.assertLessEqual(abs(first.gt_boxes - second.gt_boxes), 1)

    def test_allocation_places_one_image_in_each_arm_and_alternates_timing_order(self):
        pairs = [(candidate(f"{index}a.jpg", "daytime", 2), candidate(f"{index}b.jpg", "daytime", 2))
                 for index in range(2)]
        result = allocate_pairs(pairs, Random(42))
        self.assertEqual([row["order"] for row in result], [1, 2, 3, 4])
        self.assertEqual([row["pair_id"] for row in result], [1, 1, 2, 2])
        self.assertEqual([row["arm"] for row in result], ["manual", "ai_assisted", "ai_assisted", "manual"])

    def test_assisted_archive_filters_scores_and_writes_empty_five_column_labels(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("a", "b"):
                Image.new("RGB", (20, 20)).save(root / f"{name}.jpg")
            labels = root / "labels"
            labels.mkdir()
            line = "2 0.5 0.5 1 1\n"
            (labels / "a.txt").write_text(line * 2, encoding="utf-8")
            (labels / "b.txt").write_text(line, encoding="utf-8")
            boxes = {"a.jpg": [Box(2, (0, 0, 1, 1), 0.3), Box(2, (0, 0, 1, 1), 0.8)],
                     "b.jpg": [Box(2, (0, 0, 1, 1), 0.5)]}
            exported = root / "assisted.zip"
            counts = write_assisted_dataset(exported, root, root, list(boxes), boxes,
                                            ConfidencePolicy(0.5), TaxonomyMapper())
            self.assertEqual(counts, {"a.jpg": 1, "b.jpg": 0})
            with ZipFile(exported) as archive:
                self.assertEqual(archive.read("val.txt").decode().splitlines(), ["images/val/a.jpg", "images/val/b.jpg"])
                self.assertEqual(archive.read("labels/val/a.txt").decode(), line)
                self.assertEqual(archive.read("labels/val/b.txt"), b"")


if __name__ == "__main__":
    unittest.main()
