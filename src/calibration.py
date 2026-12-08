"""Filter existing predictions and compare confidence thresholds with correction cost."""

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite

from scripts.evaluate import score_dataset
from src.confidence import ConfidencePolicy
from src.evaluation_io import Box
from src.taxonomy_mapper import TaxonomyMapper


@dataclass(frozen=True)
class CostWeights:
    add: float
    delete: float

    def __post_init__(self) -> None:
        if any(type(value) not in (int, float) or not isfinite(value) or value < 0
               for value in (self.add, self.delete)):
            raise ValueError("Correction cost weights must be finite numbers greater than or equal to zero")

    def cost(self, *, fn: int, fp: int) -> float:
        """Count each missed or extra box once. Decimal preserves configured ties."""
        return float(fn * Decimal(str(self.add)) + fp * Decimal(str(self.delete)))


def cost_reduction(baseline: float, candidate: float) -> float | None:
    return (baseline - candidate) / baseline * 100 if baseline else None


def filter_predictions(predictions: dict[str, list[Box]], policy: ConfidencePolicy) -> dict[str, list[Box]]:
    """Apply strict confidence filtering while preserving image inventory and label order."""
    filtered = {}
    for image, boxes in predictions.items():
        try:
            filtered[image] = [box for box in boxes if policy.accepts(box.class_id, box.confidence)]
        except ValueError as error:
            raise ValueError(f"{image}: {error}") from error
    return filtered


def evaluate_boxes(predictions: dict[str, list[Box]], ground_truth: dict[str, list[Box]],
                   mapper: TaxonomyMapper, iou: float, weights: CostWeights) -> tuple[dict, list[dict]]:
    overall, classes, _, _ = score_dataset(predictions, ground_truth, mapper, iou, True, compute_ap=False)
    micro = {"total_images": overall["total_images"], **overall["micro"]}
    for row in (micro, *classes):
        row.pop("ap50", None)
        row["correction_cost"] = weights.cost(fn=row["fn"], fp=row["fp"])
    return micro, classes


def choices(rows: list[dict]) -> dict:
    """Select reproducibly. Cost ties favor recall, then precision, then lower threshold."""
    populated = [row for row in rows if row["predicted_boxes"]]
    return {
        "best_cost": min(rows, key=lambda row: (row["correction_cost"], -row["recall"],
                                                 -row["precision"], row["threshold"])),
        "best_f1": min(rows, key=lambda row: (-row["f1"], row["correction_cost"], -row["recall"], row["threshold"])),
        "best_recall": min(rows, key=lambda row: (-row["recall"], row["correction_cost"],
                                                   -row["precision"], row["threshold"])),
        "best_precision": min(populated, key=lambda row: (-row["precision"], row["correction_cost"],
                                                            -row["recall"], row["threshold"])) if populated else None,
    }


def class_choices(rows: list[dict], mapper: TaxonomyMapper, fallback: float,
                  min_ground_truth: int) -> tuple[ConfidencePolicy, list[dict]]:
    thresholds, details = {}, []
    for entry in mapper.classes:
        class_rows = [row for row in rows if row["project_id"] == entry.project_id]
        support = class_rows[0]["ground_truth_boxes"]
        optimized = support >= min_ground_truth
        selected = choices(class_rows) if optimized else None
        chosen = selected["best_cost"]["threshold"] if selected is not None else fallback
        thresholds[entry.project_id] = chosen
        details.append({"project_id": entry.project_id, "class_name": entry.bdd_name, "ground_truth_boxes": support,
                        "selected_threshold": chosen, "uses_global_fallback": not optimized,
                        "best_f1": selected["best_f1"] if selected else None,
                        "best_cost": selected["best_cost"] if selected else None})
    return ConfidencePolicy(fallback, thresholds), details


def compare_predictions(offline: dict[str, list[Box]], direct: dict[str, list[Box]]) -> dict:
    """Compare each serialized detection with the archived direct inference in label order."""
    if offline.keys() != direct.keys():
        raise ValueError("Incomparable image inventories for offline and direct inference")
    differences = []
    for image, direct_boxes in direct.items():
        offline_boxes = offline[image]
        if len(offline_boxes) != len(direct_boxes) or any(
            a.class_id != b.class_id or abs(a.confidence - b.confidence) > 1e-6
            or any(abs(x - y) > 1.5e-6 for x, y in zip(a.xyxy, b.xyxy, strict=True))
            for a, b in zip(offline_boxes, direct_boxes)
        ):
            differences.append(image)
    return {"consistent": not differences, "images_compared": len(direct),
            "direct_boxes": sum(map(len, direct.values())), "offline_boxes": sum(map(len, offline.values())),
            "different_images": differences, "confidence_tolerance": 1e-6, "normalized_xyxy_tolerance": 1.5e-6}
