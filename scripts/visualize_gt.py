"""Render side-by-side Ground Truth and saved YOLO pre-labels for visual QA."""

import argparse
import csv
import logging
from collections import Counter
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFont

from scripts.evaluate import iou_threshold, read_ground_truth
from scripts.inference import positive_int
from src.evaluation_io import (GROUND_TRUTH_DIR, ROOT, Box, display_path, image_label_names,
                               read_inference_summary, read_predictions, staged_output, write_json)
from src.evaluation_metrics import ImageMatches, match_image
from src.taxonomy_mapper import DEFAULT_CONFIG, TaxonomyMapper


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = ROOT / "outputs" / "gt_visualization"
BACKGROUND = "#101820"
PANEL_HEADER = "#202d38"
TEXT = "#f1f5f9"
MUTED = "#aebfcd"
COLORS = {"TP": "#60edb4", "FN": "#ffbd61", "FP": "#ff82b5"}


def select_review_images(names: list[str], limit: int, seed: int, image_list: Path | None) -> list[str]:
    """Use a deterministic sample or an explicit file with one exact name per line."""
    if image_list is None:
        ordered = sorted(names)
        return sorted(Random(seed).sample(ordered, min(limit, len(ordered))))

    selected = [line.strip() for line in image_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not selected:
        raise ValueError(f"{image_list}: image list is empty")
    image_label_names(selected)
    unknown = sorted(set(selected) - set(names))
    if unknown:
        raise ValueError(f"{image_list}: images outside the GT and prediction cohort: {', '.join(unknown)}")
    return selected


def pixel_box(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Project normalized XYXY coordinates onto the source image pixel grid."""
    width, height = size
    x1, y1, x2, y2 = box.xyxy
    return (min(width - 1, round(x1 * width)), min(height - 1, round(y1 * height)),
            min(width - 1, round(x2 * width)), min(height - 1, round(y2 * height)))


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for filename in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(filename, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_panel(image: Image.Image, boxes: list[Box], unmatched: list[int], unmatched_label: str,
               class_names: dict[int, str], label_mode: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont
               ) -> Image.Image:
    """Draw matched boxes in green and highlight unmatched boxes in the panel's error color."""
    panel = image.copy()
    draw = ImageDraw.Draw(panel)
    unmatched_indices = set(unmatched)
    tags = []
    # Highlight unmatched boxes last so they stay visible over intersecting TP outlines.
    for index in sorted(range(len(boxes)), key=unmatched_indices.__contains__):
        box = boxes[index]
        status = unmatched_label if index in unmatched_indices else "TP"
        color = COLORS[status]
        x1, y1, x2, y2 = pixel_box(box, image.size)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2 if status == "TP" else 3)
        if label_mode == "none" or (label_mode == "errors" and status == "TP"):
            continue
        confidence = f"  {box.confidence:.2f}" if box.confidence is not None else ""
        tags.append((x1, y1, y2, color, f"{status}  {class_names[box.class_id]}{confidence}"))

    # Place tags above the box first, with below/inside positions for crowded regions.
    occupied = []
    for x1, y1, y2, color, text in reversed(tags):
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tag_width, tag_height = right - left + 8, bottom - top + 6
        if tag_width > image.width or tag_height > image.height:
            continue
        x = min(x1, image.width - tag_width)
        for y in (y1 - tag_height - 2, y2 + 2, y1 + 2):
            if not 0 <= y <= image.height - tag_height:
                continue
            rect = (x, y, x + tag_width - 1, y + tag_height - 1)
            if any(rect[0] <= other[2] and rect[2] >= other[0] and rect[1] <= other[3] and rect[3] >= other[1]
                   for other in occupied):
                continue
            draw.rectangle(rect, fill=BACKGROUND, outline=color)
            draw.text((x + 4 - left, y + 3 - top), text, font=font, fill=TEXT)
            occupied.append(rect)
            break
    return panel


def render_comparison(image: Image.Image, name: str, gt: list[Box], pred: list[Box], matches: ImageMatches,
                      class_names: dict[int, str], threshold: float, label_mode: str, *,
                      include_original: bool = False, right_title: str = "Pre-label") -> Image.Image:
    """Build both overlays at native image resolution with a shared match legend."""
    margins, gap, header, footer = 16, 12, 80, 44
    panel_width = max(320, image.width)
    panels = ((gt, matches.false_negatives, "FN", "Ground Truth"),
              (pred, matches.false_positives, "FP", right_title))
    if include_original:
        panels = ((None, [], "", "Original"), *panels)
    canvas = Image.new("RGB", (2 * margins + len(panels) * (panel_width + gap) - gap,
                                header + image.height + footer), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    title_font, panel_font, label_font = load_font(21), load_font(16), load_font(14)
    draw.text((margins, 12), f"{name}  |  IoU >= {threshold:g}", font=title_font, fill=TEXT)

    for column, (boxes, unmatched, kind, title) in enumerate(panels):
        offset = margins + column * (panel_width + gap)
        draw.rounded_rectangle((offset, 43, offset + panel_width - 1, header - 5), radius=5, fill=PANEL_HEADER)
        heading = f"{title}  |  {len(boxes)} boxes  |  {len(unmatched)} {kind}" if boxes is not None else title
        draw.text((offset + 10, 53), heading, font=panel_font, fill=TEXT)
        panel = draw_panel(image, boxes, unmatched, kind, class_names, label_mode, label_font) if boxes is not None else image
        canvas.paste(panel, (offset + (panel_width - image.width) // 2, header))

    x, y = margins, header + image.height + 14
    for kind, label in (("TP", "TP matched"), ("FN", "FN missed"), ("FP", "FP extra or wrong")):
        draw.rectangle((x, y + 3, x + 9, y + 12), fill=COLORS[kind])
        draw.text((x + 16, y), label, font=label_font, fill=MUTED)
        x += 38 + round(draw.textlength(label, font=label_font))
    return canvas


def visualize(args: argparse.Namespace, mapper: TaxonomyMapper) -> dict:
    """Validate existing artifacts, render the selected images and publish them together."""
    ground_truth, gt_summary = read_ground_truth(args.gt_dir, mapper)
    inference = read_inference_summary(args.pred_dir, mapper)
    predictions, has_confidence = read_predictions(args.pred_dir, list(ground_truth), mapper, inference)
    names = select_review_images(list(ground_truth), args.limit, args.seed, args.image_list)
    source = args.images_dir if args.images_dir is not None else ROOT / gt_summary["source_images"]
    if not source.exists():
        raise FileNotFoundError(f"Image source does not exist: {source}. Provide --images-dir for moved images.")
    source_is_dir = source.is_dir()
    input_root = source if source_is_dir else source.parent
    dimensions = {entry["image"]: (entry["width"], entry["height"]) for entry in gt_summary["images"]}
    class_names = {entry.project_id: entry.bdd_name for entry in mapper.classes}
    rows, totals = [], Counter(dict.fromkeys(("gt_boxes", "predicted_boxes", "tp", "fp", "fn"), 0))
    LOGGER.info("Rendering %d images from %s", len(names), source)
    with staged_output(args.output_dir, args.gt_dir, args.pred_dir, input_root) as stage:
        images_out = stage / "comparisons"
        images_out.mkdir()
        for name in names:
            path = input_root / name if source_is_dir else source
            if path.name != name or not path.is_file():
                raise FileNotFoundError(f"Image {name} is missing from source {source}")
            with Image.open(path) as original:
                if original.size != dimensions[name]:
                    raise ValueError(f"{path}: image size {original.size} differs from GT manifest {dimensions[name]}")
                image = original.convert("RGB")
            gt, pred = ground_truth[name], predictions[name]
            matches = match_image(pred, gt, args.iou_threshold)
            output = images_out / f"{Path(name).stem}.jpg"
            composite = render_comparison(image, name, gt, pred, matches, class_names, args.iou_threshold,
                                          args.box_labels)
            composite.save(output, quality=94, subsampling=0)
            metrics = {"gt_boxes": len(gt), "predicted_boxes": len(pred), "tp": len(matches.true_positives),
                       "fp": len(matches.false_positives), "fn": len(matches.false_negatives)}
            totals.update(metrics)
            rows.append({"image": name, "comparison": output.relative_to(stage).as_posix(), **metrics})
        with (stage / "review_index.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {"ground_truth_dir": display_path(args.gt_dir), "prelabels_dir": display_path(args.pred_dir),
                   "image_source": display_path(source), "confidence_available": has_confidence,
                   "inference_confidence_threshold": inference["confidence_threshold"],
                   "confidence_profile": inference.get("confidence_profile"),
                   "iou_threshold": args.iou_threshold, "box_labels": args.box_labels,
                   "selection": {"image_list": display_path(args.image_list)} if args.image_list else
                   {"seed": args.seed, "limit": args.limit}, "total_images": len(rows), "totals": dict(totals)}
        write_json(stage / "review_summary.json", summary)
    LOGGER.info("Saved %d comparisons to %s", len(rows), args.output_dir)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True, help="Existing inference output directory.")
    parser.add_argument("--gt-dir", type=Path, default=GROUND_TRUTH_DIR)
    parser.add_argument("--images-dir", type=Path, help="Override the source in gt_summary.json.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--iou-threshold", type=iou_threshold, default=0.5)
    parser.add_argument("--box-labels", choices=("all", "errors", "none"), default="all")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=positive_int, default=20, help="Maximum size of the random review sample.")
    selection.add_argument("--image-list", type=Path, help="One exact image filename per line, in review order.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        visualize(args, TaxonomyMapper(args.taxonomy))
    except (OSError, ValueError, KeyError) as error:
        LOGGER.error("GT visualization failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
