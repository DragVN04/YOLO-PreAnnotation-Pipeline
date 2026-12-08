"""One-to-one matching, metrics and diagnostics for object detection."""

from bisect import bisect_left
from dataclasses import dataclass

from src.evaluation_io import Box, Coordinates


AP_IOU = 0.5
LOCALIZATION_MIN_IOU = 0.1
ERROR_TYPES = ("missing_object", "false_detection", "duplicate_detection",
               "localization_error", "classification_error")


@dataclass(frozen=True)
class Match:
    prediction: int
    ground_truth: int
    iou: float


@dataclass(frozen=True)
class ImageMatches:
    true_positives: list[Match]
    false_positives: list[int]
    false_negatives: list[int]


def intersection_over_union(first: Coordinates, second: Coordinates) -> float:
    """Calculate intersection area divided by union area for two XYXY boxes."""
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = width * height
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0


def _best_overlap(prediction: Box, ground_truth: list[Box], indices: set[int],
                  same_class: bool) -> tuple[int | None, float]:
    best_index, best_iou = None, 0.0
    for index in sorted(indices):
        target = ground_truth[index]
        if (prediction.class_id == target.class_id) != same_class:
            continue
        overlap = intersection_over_union(prediction.xyxy, target.xyxy)
        if overlap > best_iou:
            best_index, best_iou = index, overlap
    return best_index, best_iou


def match_image(predictions: list[Box], ground_truth: list[Box], threshold: float) -> ImageMatches:
    """Process predictions by descending score, breaking ties by label order."""
    remaining_gt = set(range(len(ground_truth)))
    order = sorted(range(len(predictions)), key=lambda index: -(predictions[index].confidence or 0.0))
    matches, false_positives = [], []
    for index in order:
        target, overlap = _best_overlap(predictions[index], ground_truth, remaining_gt, same_class=True)
        if target is not None and overlap >= threshold:
            matches.append(Match(index, target, overlap))
            remaining_gt.remove(target)
        else:
            false_positives.append(index)
    return ImageMatches(matches, false_positives, sorted(remaining_gt))


@dataclass
class Tally:
    ground_truth_boxes: int = 0
    predicted_boxes: int = 0
    tp: int = 0
    iou_sum: float = 0.0

    def add_tp(self, overlap: float) -> None:
        self.tp += 1
        self.iou_sum += overlap

    @classmethod
    def combine(cls, tallies: list["Tally"]) -> "Tally":
        return cls(sum(row.ground_truth_boxes for row in tallies), sum(row.predicted_boxes for row in tallies),
                   sum(row.tp for row in tallies), sum(row.iou_sum for row in tallies))

    def metrics(self) -> dict[str, int | float | None]:
        """Derive FP and FN from counts so each box is accounted for once."""
        gt, pred = self.ground_truth_boxes, self.predicted_boxes
        return {
            "ground_truth_boxes": gt, "predicted_boxes": pred,
            "tp": self.tp, "fp": pred - self.tp, "fn": gt - self.tp,
            "precision": self.tp / pred if pred else 0.0,
            "recall": self.tp / gt if gt else 0.0,
            "f1": 2 * self.tp / (pred + gt) if pred + gt else 0.0,
            "mean_tp_iou": self.iou_sum / self.tp if self.tp else None,
        }


def average_precision_50(ranked: list[tuple[float, bool]], gt_count: int) -> float | None:
    """Integrate the interpolated precision envelope at 101 recall levels."""
    if not gt_count:
        return None
    if not ranked:
        return 0.0
    recall, precision = [], []
    tp = 0
    # Tied scores retain the image and label order supplied by the caller.
    for rank, (_, matched) in enumerate(sorted(ranked, key=lambda row: -row[0]), start=1):
        tp += matched
        recall.append(tp / gt_count)
        precision.append(tp / rank)
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    precision.append(0.0)  # At unattained recall levels, interpolated precision is zero.
    return sum(precision[bisect_left(recall, level / 100)] for level in range(101)) / 101


def analyze_errors(predictions: list[Box], ground_truth: list[Box], matches: ImageMatches,
                   threshold: float) -> list[dict]:
    """Assign mutually exclusive error diagnoses without changing TP, FP or FN."""
    errors = []
    remaining_gt = set(matches.false_negatives)
    matched_gt = {match.ground_truth for match in matches.true_positives}
    remaining_predictions = dict.fromkeys(matches.false_positives)

    def record(error_type: str, pred: int | None, gt: int | None, overlap: float | None) -> None:
        errors.append({
            "type": error_type,
            "prediction_index": pred + 1 if pred is not None else None,
            "prediction_class_id": predictions[pred].class_id if pred is not None else None,
            "confidence": predictions[pred].confidence if pred is not None else None,
            "ground_truth_index": gt + 1 if gt is not None else None,
            "ground_truth_class_id": ground_truth[gt].class_id if gt is not None else None,
            "iou": overlap,
        })
        if pred is not None:
            del remaining_predictions[pred]
        if gt is not None and error_type != "duplicate_detection":
            remaining_gt.remove(gt)

    for index in list(remaining_predictions):
        target, overlap = _best_overlap(predictions[index], ground_truth, matched_gt, same_class=True)
        if target is not None and overlap >= threshold:
            record("duplicate_detection", index, target, overlap)

    for index in list(remaining_predictions):
        target, overlap = _best_overlap(predictions[index], ground_truth, remaining_gt, same_class=False)
        if target is not None and overlap >= threshold:
            record("classification_error", index, target, overlap)

    for index in list(remaining_predictions):
        target, overlap = _best_overlap(predictions[index], ground_truth, remaining_gt, same_class=True)
        if target is not None and LOCALIZATION_MIN_IOU <= overlap < threshold:
            record("localization_error", index, target, overlap)

    for index in list(remaining_predictions):
        record("false_detection", index, None, None)
    for target in sorted(remaining_gt):
        record("missing_object", None, target, None)
    return errors
