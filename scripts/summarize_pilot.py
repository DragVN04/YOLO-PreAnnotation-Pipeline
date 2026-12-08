"""Compare the final CVAT labels and measured timing of both pilot arms."""

import argparse
import csv
import logging
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from scripts.evaluate import iou_threshold, read_ground_truth, score_dataset
from scripts.prepare_gt import normalize_box
from scripts.prepare_pilot import LOG_FIELDS, OUTPUT_DIR, write_csv
from src.evaluation_io import ROOT, Box, check_inventory, display_path, read_json_object, staged_output, write_json
from src.taxonomy_mapper import DEFAULT_CONFIG, TaxonomyMapper


ARMS = {"manual": "Manual", "ai_assisted": "AI-assisted"}
LOGGER = logging.getLogger(__name__)


def read_cvat_boxes(path: Path, sizes: dict[str, tuple[int, int]], mapper: TaxonomyMapper) -> dict[str, list[Box]]:
    """Load a CVAT for images XML or ZIP, checking the exact frame names and dimensions."""
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            entries = [entry for entry in archive.infolist() if Path(entry.filename).name == "annotations.xml"]
            if len(entries) != 1:
                raise ValueError(f"{path}: expected exactly one annotations.xml")
            with archive.open(entries[0]) as handle:
                root = ET.parse(handle).getroot()
    else:
        root = ET.parse(path).getroot()
    if root.tag != "annotations" or root.findall("track"):
        raise ValueError(f"{path}: expected CVAT for images annotations")

    result = {}
    for frame in root.findall("image"):
        name = Path(frame.attrib["name"].replace("\\", "/")).name
        if name in result or name not in sizes:
            raise ValueError(f"{path}: repeated or unexpected image {name}")
        width, height = (int(frame.attrib[key]) for key in ("width", "height"))
        if (width, height) != sizes[name]:
            raise ValueError(f"{path}: dimensions differ from Ground Truth for {name}")
        boxes = []
        for shape in frame:
            label = shape.get("label")
            entry = mapper.map_bdd(label).entry
            if shape.tag != "box" or entry is None:
                raise ValueError(f"{path}: unsupported shape or class in {name}: {shape.tag} {label!r}")
            source = dict(zip(("x1", "y1", "x2", "y2"),
                              (float(shape.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr")), strict=True))
            normalize_box(source, width, height)
            boxes.append(Box(entry.project_id, (source["x1"] / width, source["y1"] / height,
                                                source["x2"] / width, source["y2"] / height)))
        result[name] = boxes
    check_inventory(set(sizes), set(result), path)
    return result


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def timing_summary(entries: list[dict], manifest: list[dict]) -> dict:
    """Report time savings only when all paired times are present and not marked synthetic."""
    keys = LOG_FIELDS[:4]
    expected = {tuple(row[key] for key in keys): row for row in manifest}
    identities = Counter(tuple(row.get(key) for key in keys) for row in entries)
    synthetic = malformed = incomplete = 0
    details, valid = [], {}
    for line, row in enumerate(entries, 2):
        identity = tuple(row.get(key) for key in keys)
        issues = []
        if identity not in expected or identities[identity] > 1:
            issues.append("invalid_or_duplicate_identity")
        if any(marker in str(value).casefold() for value in row.values()
               for marker in ("synthetic", "simulated", "not measured", "ước lượng", "mô phỏng")):
            synthetic += 1
            issues.append("synthetic")
        try:
            times = {key: float(row[key]) for key in LOG_FIELDS[5:7] if (row.get(key) or "").strip()}
            if len(times) != 2:
                incomplete += 1
                issues.append("missing_time")
            counts = [int(row[key]) for key in LOG_FIELDS[7:11] if (row.get(key) or "").strip()]
            if None in row or any(not isfinite(value) or value < 0 for value in times.values()) or any(n < 0 for n in counts):
                raise ValueError("Invalid measurement")
        except (ValueError, AttributeError):
            malformed += 1
            issues.append("invalid_numeric_columns")
        if issues:
            details.append({"line": line, "image": row.get("image"), "issues": issues})
        else:
            valid[identity] = {**times, "total_seconds": sum(times.values())}

    missing = expected.keys() - identities.keys()
    timing = {"synthetic_rows": synthetic, "malformed_rows": malformed, "incomplete_rows": incomplete,
              "missing_images": sorted(expected[key]["image"] for key in missing),
              "issues": details, "by_arm": None, "time_saved_pct": None, "speed_up": None, "by_pair": []}
    timing["rows"] = [{**dict(zip(keys, identity, strict=True)),
                       **valid.get(identity, dict.fromkeys((*LOG_FIELDS[5:7], "total_seconds")))} for identity in expected]
    if not details and not missing and manifest:
        totals, pairs = {}, {}
        for row in timing["rows"]:
            pairs.setdefault(row["pair_id"], {"pair_id": row["pair_id"]})[row["arm"]] = row["total_seconds"]
        for arm in ARMS:
            group = [row for row in timing["rows"] if row["arm"] == arm]
            if not group:
                return timing
            scores = {key: sum(row[key] for row in group) for key in (*LOG_FIELDS[5:7], "total_seconds")}
            gt_total = sum(int(row.get("gt_boxes", 0)) for row in manifest if row["arm"] == arm)
            scores.update(seconds_per_image=scores["total_seconds"] / len(group),
                          avg_annotation_seconds=scores["annotation_seconds"] / len(group),
                          avg_review_seconds=scores["review_seconds"] / len(group),
                          median_seconds=median(row["total_seconds"] for row in group),
                          seconds_per_gt=scores["total_seconds"] / gt_total if gt_total else None)
            totals[arm] = scores
        base = totals["manual"]["seconds_per_image"]
        assisted = totals["ai_assisted"]["seconds_per_image"]
        timing.update(by_arm=totals, by_pair=list(pairs.values()), speed_up=base / assisted if assisted else None,
                      time_saved_pct=(base - assisted) / base * 100 if base else None)
    return timing


def pilot_exports(pilot: Path, manual: Path | None, assisted: Path | None) -> dict[str, Path]:
    def find(filename: str) -> Path:
        found = [pilot / "exports" / f"{filename}.{ext}" for ext in ("zip", "xml")
                 if (pilot / "exports" / f"{filename}.{ext}").is_file()]
        if len(found) != 1:
            raise ValueError(f"Expected one ZIP or XML for {filename} in {pilot / 'exports'}")
        return found[0]

    return {"manual": manual or find("manual_label"), "ai_assisted": assisted or find("pre_label")}


def summarize(args: argparse.Namespace) -> None:
    pilot = args.pilot_dir
    mapper = TaxonomyMapper(args.taxonomy)
    metadata = read_json_object(pilot / "qa" / "pilot_summary.json")
    manifest = read_csv(pilot / "qa" / "pilot_manifest.csv")
    if set(row["arm"] for row in manifest) != ARMS.keys() or len({row["image"] for row in manifest}) != len(manifest):
        raise ValueError("Invalid pilot manifest image or arm assignments")
    gt_dir = ROOT / metadata["ground_truth"]
    ground_truth, gt_meta = read_ground_truth(gt_dir, mapper)
    sizes = {row["image"]: (row["width"], row["height"]) for row in gt_meta["images"]}
    log = args.log or pilot / "annotation_log.csv"
    timing = timing_summary(read_csv(log), manifest)

    exports = pilot_exports(pilot, args.manual, args.assisted)
    totals, images, classes = [], [], []
    for arm, path in exports.items():
        names = [row["image"] for row in manifest if row["arm"] == arm]
        final = read_cvat_boxes(path, {name: sizes[name] for name in names}, mapper)
        overall, per_class, per_image, _ = score_dataset(final, {name: ground_truth[name] for name in names},
                                                        mapper, args.iou_threshold, False, compute_ap=False)
        totals.append({"arm": arm, "images": overall["total_images"], **overall["micro"]})
        images.extend({"arm": arm, **row} for row in per_image)
        classes.extend({"arm": arm, **{key: value for key, value in row.items() if key != "ap50"}} for row in per_class)

    lines = ["# Kết quả pilot CVAT", "", f"Nhãn cuối được đối chiếu với BDD100K GT ở IoU ≥ {args.iou_threshold:g}.", "",
             "| Luồng | Ảnh | GT | Bbox cuối | TP | FP | FN | Precision | Recall | F1 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in totals:
        lines.append(f"| {ARMS[row['arm']]} | {row['images']} | {row['ground_truth_boxes']} | {row['predicted_boxes']} | "
                     f"{row['tp']} | {row['fp']} | {row['fn']} | {row['precision']:.2%} | {row['recall']:.2%} | {row['f1']:.2%} |")
    lines += ["", "Hai luồng sử dụng hai nhóm ảnh đã ghép cặp theo độ khó. Chỉ số trên phản ánh chất lượng của nhãn cuối trong pilot.",
              "", "## Thời gian", ""]
    if timing["by_arm"] is None:
        lines.append(f"Chưa đủ dữ liệu để tính thời gian tiết kiệm. CSV có {timing['synthetic_rows']} dòng đánh dấu số liệu ước lượng, "
                     f"{timing['malformed_rows']} dòng có cột số sai định dạng và {timing['incomplete_rows']} dòng thiếu thời gian.")
    else:
        for arm, row in timing["by_arm"].items():
            lines.append(f"- {ARMS[arm]} mất {row['annotation_seconds']:g} giây gán nhãn và {row['review_seconds']:g} giây review, "
                         f"trung bình {row['seconds_per_image']:.2f} giây/ảnh.")
        if timing["time_saved_pct"] is not None:
            lines.append(f"\nMức giảm thời gian trung bình của AI-assisted là {timing['time_saved_pct']:.2f}%.")

    output = args.output_dir or pilot / "results"
    if output.resolve().is_relative_to((pilot / "qa").resolve()) or output.resolve().is_relative_to((pilot / "exports").resolve()):
        raise ValueError("Choose an output directory outside the QA and exports directories")
    with staged_output(output, gt_dir) as stage:
        write_csv(stage / "per_image_quality.csv", tuple(images[0]), images)
        write_csv(stage / "per_class_quality.csv", tuple(classes[0]), classes)
        write_json(stage / "pilot_results.json", {"iou_threshold": args.iou_threshold,
                                                 "exports": {arm: display_path(path) for arm, path in exports.items()},
                                                 "annotation_log": display_path(log), "quality": totals, "timing": timing})
        (stage / "pilot_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("Saved pilot results to %s", output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--manual", type=Path)
    parser.add_argument("--assisted", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--iou-threshold", type=iou_threshold, default=0.5)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        summarize(parser.parse_args())
    except (OSError, ValueError, KeyError, ET.ParseError, BadZipFile) as error:
        LOGGER.error("Pilot summary failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
