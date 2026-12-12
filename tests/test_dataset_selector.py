from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from src.dataset_selector import available_sources, inventory, select_entries


class DatasetSelectorTests(unittest.TestCase):
    def test_discovery_counts_nested_sources_and_pilot_members(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            local = root / "local"
            local.mkdir()
            sources = available_sources(root, local)
            self.assertEqual(set(sources), {"train", "val", "test", "pilot", "local"})
            self.assertEqual(inventory(sources["local"]), [])
            self.assertEqual(inventory(sources["val"]), [])
            train = sources["train"]
            train.ground_truth.parent.mkdir(parents=True)
            train.ground_truth.write_text("[]", encoding="utf-8")
            (train.path / "trainA").mkdir(parents=True)
            (train.path / "trainB").mkdir()
            (train.path / "trainA/a.jpg").write_bytes(b"1")
            (train.path / "trainB/b.PNG").write_bytes(b"12")
            (train.path / "README.md").touch()
            entries = inventory(train)
            self.assertEqual(entries, [("trainA/a.jpg", 1), ("trainB/b.PNG", 2)])
            self.assertTrue(train.metadata("train", len(entries))["ground_truth_available"])
            self.assertFalse(sources["test"].metadata("test", 0)["ground_truth_available"])
            pilot = sources["pilot"].path
            pilot.parent.mkdir(parents=True)
            with ZipFile(pilot, "w") as archive:
                archive.writestr("images/val/pilot.jpg", b"123")
                archive.writestr("labels/val/pilot.txt", "")
                archive.writestr("other/pilot.png", b"ignored")
            self.assertEqual(inventory(sources["pilot"]), [("images/val/pilot.jpg", 3)])

    def test_selection_seed_and_unique_output_names(self):
        entries = [("A/car.jpg", 1), ("B/car.PNG", 2), ("C/van.jpg", 3), ("D/person.jpg", 4)]
        one = select_entries(entries, 1, "first", None)
        self.assertEqual(one, [{"source": "A/car.jpg", "name": "car.jpg", "bytes": 1}])
        all_images = select_entries(entries, 4, "first", None)
        self.assertEqual([row["source"] for row in all_images], [path for path, _ in entries])
        self.assertEqual(len({Path(row["name"]).stem.casefold() for row in all_images}), 4)
        random_images = select_entries(entries, 3, "random", 81)
        self.assertEqual(random_images, select_entries(entries, 3, "random", 81))
        self.assertEqual(len({row["source"] for row in random_images}), 3)
        for invalid, limit in ((entries, 5), ([], 1), (entries + entries[:1], 1)):
            with self.assertRaises(ValueError):
                select_entries(invalid, limit, "first", None)
