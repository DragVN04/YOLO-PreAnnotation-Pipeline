"""Prepare a matched-pair CVAT pilot from an existing labeled, scored image cohort."""

import argparse
import csv
import json
import logging
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from random import Random

import ijson
import yaml

from scripts.calibrate import INPUTS, PredictionRun, verify_filtering, verify_run_settings
from scripts.evaluate import read_ground_truth
from scripts.inference import positive_int
from scripts.prepare_gt import iter_bdd_records
from src.calibration_cohorts import image_digest, require_disjoint, require_distinct_content
from src.confidence import ConfidencePolicy, load_policy
from src.cvat_archives import write_image_archive, write_yolo_archive
from src.evaluation_io import ROOT, Box, display_path, read_json_object, staged_output, write_json
from src.taxonomy_mapper import DEFAULT_CONFIG, TaxonomyMapper


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = ROOT / "outputs" / "cvat_pilot"
CALIBRATION_METADATA = ROOT / "outputs" / "calibration" / "run_config.json"
CONFIDENCE_CONFIG = ROOT / "configs" / "calibrated_inference.yaml"
SMALL_BOX_AREA = 32 * 32
LOG_FIELDS = ("order", "pair_id", "arm", "image", "annotator", "annotation_seconds", "review_seconds",
              "added_boxes", "deleted_boxes", "adjusted_boxes", "relabelled_boxes", "notes")


@dataclass(frozen=True)
class Candidate:
    image: str
    time_of_day: str
    scene: str
    weather: str
    gt_boxes: int
    small_gt_boxes: int
    class_counts: tuple[int, ...]


def read_review_history(paths: list[Path]) -> set[str]:
    """Read image names from earlier GT visualizations and optional reviewed lists."""
    seen = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "image" not in reader.fieldnames:
                raise ValueError(f"{path}: expected an image column")
            seen.update(row["image"] for row in reader if row["image"])
    return seen


def eligible_images(hashes: dict[str, str], calibration: dict[str, str], reviewed: set[str]) -> dict[str, str]:
    """Exclude view history, calibration IDs and exact duplicate image content."""
    skipped = {Path(name).stem.casefold() for name in calibration.keys() | reviewed}
    used_digests = set(calibration.values()) | {digest for name, digest in hashes.items()
                                               if Path(name).stem.casefold() in skipped}
    eligible = {}
    for name, digest in sorted(hashes.items()):
        if Path(name).stem.casefold() not in skipped and digest not in used_digests:
            eligible[name] = digest
            used_digests.add(digest)
    return eligible


def read_candidates(gt: dict[str, list[Box]], names: set[str], gt_meta: dict, mapper: TaxonomyMapper) -> list[Candidate]:
    """Combine BDD100K scene metadata with workload measured from the prepared GT."""
    dimensions = {row["image"]: (row["width"], row["height"]) for row in gt_meta["images"]}
    source = ROOT / gt_meta["annotation_json"]
    candidates = {}
    for record in iter_bdd_records(source):
        name = record["name"]
        if name not in names:
            continue
        if name in candidates:
            raise ValueError(f"{source}: duplicate BDD100K record for {name}")
        attributes = record.get("attributes")
        keys = ("timeofday", "scene", "weather")
        if not isinstance(attributes, dict) or any(not isinstance(attributes.get(key), str) for key in keys):
            raise ValueError(f"{source}: missing time-of-day, scene or weather for {name}")
        width, height = dimensions[name]
        counts = Counter(box.class_id for box in gt[name])
        small = sum((box.xyxy[2] - box.xyxy[0]) * width * (box.xyxy[3] - box.xyxy[1]) * height < SMALL_BOX_AREA
                    for box in gt[name])
        candidates[name] = Candidate(name, attributes["timeofday"], attributes["scene"], attributes["weather"],
                                     len(gt[name]), small, tuple(counts[row.project_id] for row in mapper.classes))
    if names - candidates.keys():
        raise ValueError(f"{source}: missing BDD100K records for {', '.join(sorted(names - candidates.keys()))}")
    return [candidates[name] for name in sorted(candidates)]


def pair_distance(first: Candidate, second: Candidate) -> int:
    """Weight box count most heavily, then small boxes, class mix and scene conditions."""
    class_gap = sum(abs(a - b) for a, b in zip(first.class_counts, second.class_counts, strict=True))
    return (8 * abs(first.gt_boxes - second.gt_boxes) + 4 * abs(first.small_gt_boxes - second.small_gt_boxes)
            + class_gap + 6 * (first.scene != second.scene) + 2 * (first.weather != second.weather))


def select_pairs(candidates: list[Candidate], pairs_needed: int, rng: Random) -> list[tuple[Candidate, Candidate]]:
    """Pair within the same lighting category, then sample across lighting and density."""
    edges = [pair for pair in combinations(sorted(candidates, key=lambda row: row.image), 2)
             if pair[0].time_of_day == pair[1].time_of_day]
    rng.shuffle(edges)
    edges.sort(key=lambda pair: pair_distance(*pair))
    buckets = defaultdict(deque)
    used = set()
    for first, second in edges:
        if first.image in used or second.image in used:
            continue
        used.update((first.image, second.image))
        # Pair mean GT count bands are [0, 10), [10, 20), and [20, +inf).
        band = min((first.gt_boxes + second.gt_boxes) // 20, 2)
        buckets[first.time_of_day, band].append((first, second))

    keys = sorted(buckets)
    rng.shuffle(keys)
    chosen = []
    while len(chosen) < pairs_needed and keys:
        for key in keys[:pairs_needed - len(chosen)]:
            chosen.append(buckets[key].popleft())
        keys = [key for key in keys if buckets[key]]
    if len(chosen) != pairs_needed:
        raise ValueError(f"Only {len(chosen)} disjoint pairs with common lighting available, need {pairs_needed}")
    rng.shuffle(chosen)
    return chosen


def allocate_pairs(pairs: list[tuple[Candidate, Candidate]], rng: Random) -> list[dict]:
    """Randomize each pair across arms and alternate which arm is timed first."""
    rows = []
    for pair_id, (first, second) in enumerate(pairs, start=1):
        manual, assisted = (first, second) if rng.getrandbits(1) else (second, first)
        order = [("manual", manual), ("ai_assisted", assisted)]
        if pair_id % 2 == 0:
            order.reverse()
        for arm, candidate in order:
            rows.append({"order": len(rows) + 1, "pair_id": pair_id, "arm": arm, "image": candidate.image,
                         "time_of_day": candidate.time_of_day, "scene": candidate.scene, "weather": candidate.weather,
                         "gt_boxes": candidate.gt_boxes, "small_gt_boxes": candidate.small_gt_boxes})
    return rows


def write_images(path: Path, source: Path, names: list[str]) -> None:
    """Package original images without overlays or labels."""
    write_image_archive(path, source, names)


def write_assisted_dataset(path: Path, source: Path, pred_dir: Path, names: list[str],
                           predictions: dict[str, list[Box]], policy: ConfidencePolicy, mapper: TaxonomyMapper
                           ) -> dict[str, int]:
    """Export the same Ultralytics YOLO layout used by the existing CVAT pre-label run."""
    counts = {}

    def filtered_labels(name):
        filename = Path(name).stem + ".txt"
        rows = (pred_dir / "labels" / filename).read_text(encoding="utf-8").splitlines()
        nonempty = (line for line in rows if line.strip())
        saved = [line for line, box in zip(nonempty, predictions[name], strict=True)
                 if policy.accepts(box.class_id, box.confidence)]
        counts[name] = len(saved)
        return "".join(line + "\n" for line in saved)

    write_yolo_archive(path, source, names, filtered_labels, mapper)
    return counts


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_cvat_labels(path: Path, mapper: TaxonomyMapper) -> None:
    """Export the Raw label schema used by both CVAT tasks."""
    labels = [{"name": row.bdd_name, "type": "rectangle", "attributes": []} for row in mapper.classes]
    with path.open("x", encoding="utf-8") as handle:
        json.dump(labels, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def prepare(args: argparse.Namespace, mapper: TaxonomyMapper) -> dict:
    """Create two balanced arms, their CVAT assets and an empty measurement log."""
    gt, gt_meta = read_ground_truth(args.gt_dir, mapper)
    run = PredictionRun.load(args.pred_dir, list(gt), mapper)
    calibration = read_json_object(args.calibration_metadata)
    verify_run_settings(PredictionRun({}, calibration["inference"]), run)
    verify_filtering(run)
    policy = load_policy(args.confidence_config, mapper)
    if policy.minimum([row.project_id for row in mapper.classes]) < run.floor:
        raise ValueError(f"Saved confidence floor {run.floor:g} exceeds a selected confidence threshold")

    source = args.images_dir if args.images_dir is not None else ROOT / gt_meta["source_images"]
    history = sorted(set(ROOT.glob("outputs/gt_visualization*/review_index.csv")) | set(args.exclude_review_csv))
    reviewed = read_review_history(history)
    known_calibration = calibration["calibration_images_sha256"]
    hashes = {name: image_digest(source / name) for name in gt}
    eligible = eligible_images(hashes, known_calibration, reviewed)
    LOGGER.info("Preparing %d pairs from %d eligible images", args.pairs, len(eligible))
    candidates = read_candidates(gt, set(eligible), gt_meta, mapper)
    rng = Random(args.seed)
    rows = allocate_pairs(select_pairs(candidates, args.pairs, rng), rng)
    arms = {arm: [row["image"] for row in rows if row["arm"] == arm] for arm in ("manual", "ai_assisted")}
    require_disjoint(arms["manual"], arms["ai_assisted"])
    require_distinct_content(*({name: hashes[name] for name in names} for names in arms.values()))

    with staged_output(args.output_dir, args.gt_dir, args.pred_dir, source) as stage:
        write_cvat_labels(stage / "cvat_labels.json", mapper)
        write_images(stage / "manual_images.zip", source, arms["manual"])
        write_images(stage / "ai_assisted_images.zip", source, arms["ai_assisted"])
        prelabels = write_assisted_dataset(stage / "ai_assisted_yolo.zip", source, args.pred_dir, arms["ai_assisted"],
                                          run.boxes, policy, mapper)
        logs = [{field: row[field] for field in LOG_FIELDS[:4]} for row in rows]
        write_csv(stage / "annotation_log.csv", LOG_FIELDS, logs)
        qa = stage / "qa"
        qa.mkdir()
        write_csv(qa / "pilot_manifest.csv", tuple(rows[0]), rows)
        arm_summary = {}
        for arm, images in arms.items():
            group = [row for row in rows if row["arm"] == arm]
            arm_summary[arm] = {"images": len(images), "gt_boxes": sum(row["gt_boxes"] for row in group),
                                "small_gt_boxes": sum(row["small_gt_boxes"] for row in group),
                                "time_of_day": dict(Counter(row["time_of_day"] for row in group)),
                                "image_sha256": {name: hashes[name] for name in images}}
        summary = {"seed": args.seed, "pairs": args.pairs, "eligible_images": len(eligible), "candidate_images": len(gt),
                   "excluded_images": len(gt) - len(eligible), "small_box_area_px2": SMALL_BOX_AREA,
                   "source_images": display_path(source), "ground_truth": display_path(args.gt_dir),
                   "prediction_run": display_path(args.pred_dir), "prediction_floor": run.floor,
                   "calibration_metadata": display_path(args.calibration_metadata),
                   "excluded_review_csv": [display_path(path) for path in history],
                   "confidence_config": display_path(args.confidence_config), "confidence": policy.config(mapper),
                   "class_names": [row.bdd_name for row in mapper.classes], "arms": arm_summary,
                   "ai_assisted_prelabels": {"total_boxes": sum(prelabels.values()), "per_image": prelabels}}
        write_json(qa / "pilot_summary.json", summary)
    LOGGER.info("Saved %d Manual + %d AI-assisted images to %s", args.pairs, args.pairs, args.output_dir)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, default=INPUTS / "validation_gt")
    parser.add_argument("--pred-dir", type=Path, default=INPUTS / "validation_005")
    parser.add_argument("--calibration-metadata", type=Path, default=CALIBRATION_METADATA)
    parser.add_argument("--confidence-config", type=Path, default=CONFIDENCE_CONFIG)
    parser.add_argument("--images-dir", type=Path, help="Override the candidate GT image source.")
    parser.add_argument("--exclude-review-csv", type=Path, action="append", default=[],
                        help="Additional CSV with an image column for previously viewed files. Repeat to add more.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pairs", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        prepare(args, TaxonomyMapper(args.taxonomy))
    except (OSError, ValueError, KeyError, ijson.JSONError, yaml.YAMLError) as error:
        LOGGER.error("Pilot preparation failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
