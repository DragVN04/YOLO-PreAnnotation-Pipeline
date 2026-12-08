import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageColor

from scripts.visualize_gt import COLORS, draw_panel, load_font, pixel_box, select_review_images
from src.evaluation_io import Box


class VisualizationTests(unittest.TestCase):
    def test_normalized_coordinates_scale_to_each_axis_and_stop_at_image_edge(self):
        self.assertEqual(pixel_box(Box(2, (0.25, 0.5, 1, 1)), (200, 80)), (50, 40, 199, 79))

    def test_overlay_distinguishes_matches_and_misses_without_changing_source(self):
        image = Image.new("RGB", (100, 80), "black")
        boxes = [Box(2, (0.1, 0.25, 0.3, 0.5)), Box(0, (0.6, 0.25, 0.9, 0.5))]
        rendered = draw_panel(image, boxes, [1], "FN", {2: "car", 0: "person"}, "none", load_font(14))
        self.assertEqual(rendered.getpixel((10, 20)), ImageColor.getrgb(COLORS["TP"]))
        self.assertEqual(rendered.getpixel((60, 20)), ImageColor.getrgb(COLORS["FN"]))
        self.assertEqual(image.getpixel((60, 20)), (0, 0, 0))

    def test_seeded_sample_is_reproducible_and_supports_small_cohorts(self):
        names = [f"{i:02}.jpg" for i in range(10)]
        first = select_review_images(names, 3, 42, None)
        self.assertEqual(first, select_review_images(list(reversed(names)), 3, 42, None))
        self.assertEqual(len(first), 3)
        self.assertEqual(select_review_images(names, 20, 42, None), names)

    def test_image_list_preserves_order_and_rejects_unknown_or_duplicate_names(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.txt"
            names = ["a.jpg", "b.jpg"]
            path.write_text("b.jpg\na.jpg\n", encoding="utf-8-sig")
            self.assertEqual(select_review_images(names, 1, 42, path), ["b.jpg", "a.jpg"])
            path.write_text("unknown.jpg\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside.*unknown.jpg"):
                select_review_images(names, 20, 42, path)
            path.write_text("b.jpg\nb.jpg\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate.*b.jpg"):
                select_review_images(names, 20, 42, path)


if __name__ == "__main__":
    unittest.main()
