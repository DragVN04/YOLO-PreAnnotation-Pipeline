"""Infer unique edits from initial and final bounding box snapshots."""

from collections import Counter

from src.evaluation_io import Box
from src.evaluation_metrics import intersection_over_union


EDIT_TYPES = ("unchanged", "adjusted", "relabelled", "adjusted_and_relabelled", "deleted", "added")


def compare_boxes(initial: list[Box], final: list[Box], size: tuple[int, int], iou: float = 0.5,
                  tolerance_px: float = 1.0) -> tuple[dict, list[dict]]:
    """Match in order of unchanged boxes, then IoU, with no repeated box assignments."""
    edges = []
    for before, first in enumerate(initial):
        for after, second in enumerate(final):
            overlap = intersection_over_union(first.xyxy, second.xyxy)
            same_class = first.class_id == second.class_id
            same_position = all(abs(a - b) * axis <= tolerance_px + 1e-9
                                for a, b, axis in zip(first.xyxy, second.xyxy, size * 2, strict=True))
            if overlap >= iou or same_position:
                edges.append((not (same_position and same_class), not same_position, -overlap,
                              not same_class, before, after))
    used_initial, used_final, events = set(), set(), []
    for _, moved, negative_iou, relabelled, before, after in sorted(edges):
        if before in used_initial or after in used_final:
            continue
        kind = ("adjusted_and_relabelled" if moved else "relabelled") if relabelled else (
            "adjusted" if moved else "unchanged")
        events.append({"type": kind, "initial_index": before + 1, "final_index": after + 1, "iou": -negative_iou})
        used_initial.add(before)
        used_final.add(after)
    events.extend({"type": "deleted", "initial_index": index + 1, "final_index": None, "iou": None}
                  for index in range(len(initial)) if index not in used_initial)
    events.extend({"type": "added", "initial_index": None, "final_index": index + 1, "iou": None}
                  for index in range(len(final)) if index not in used_final)
    counts = Counter(event["type"] for event in events)
    return {"initial_boxes": len(initial), "final_boxes": len(final),
            **{kind: counts[kind] for kind in EDIT_TYPES}}, events


def edit_rates(counts: dict) -> dict[str, float | None]:
    initial, final = counts["initial_boxes"], counts["final_boxes"]
    return {"acceptance_rate_pct": counts["unchanged"] / initial * 100 if initial else None,
            "correction_rate_pct": (initial - counts["unchanged"]) / initial * 100 if initial else None,
            "addition_rate_pct": counts["added"] / final * 100 if final else None}
