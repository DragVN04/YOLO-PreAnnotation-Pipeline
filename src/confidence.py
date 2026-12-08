"""Confidence threshold policy shared by calibration and inference."""

import struct
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.taxonomy_mapper import TaxonomyMapper


def probability(value: object) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"Expected a finite confidence in [0, 1], got {value!r}")
    return float(value)


def float32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


@dataclass(frozen=True)
class ConfidencePolicy:
    global_threshold: float
    per_class: dict[int, float] = field(default_factory=dict)

    def threshold(self, class_id: int) -> float:
        return self.per_class.get(class_id, self.global_threshold)

    def accepts(self, class_id: int, score: float | None) -> bool:
        # Ultralytics compares float32 scores against a scalar cast to the tensor dtype.
        return probability(score) > float32(self.threshold(class_id))

    def minimum(self, class_ids: list[int]) -> float:
        return min(self.threshold(class_id) for class_id in class_ids)

    def config(self, mapper: TaxonomyMapper) -> dict:
        return {"mode": "per_class" if self.per_class else "global", "global_threshold": self.global_threshold,
                "per_class": {row.bdd_name: self.per_class[row.project_id] for row in mapper.classes
                              if row.project_id in self.per_class}}


def parse_policy(data: object, mapper: TaxonomyMapper) -> ConfidencePolicy:
    if not isinstance(data, dict) or data.get("mode") not in ("global", "per_class"):
        raise ValueError("Expected confidence mode 'global' or 'per_class'")
    thresholds = data.get("per_class", {})
    if not isinstance(thresholds, dict) or (data["mode"] == "global" and thresholds):
        raise ValueError("per_class thresholds require confidence mode 'per_class'")
    classes = {row.bdd_name: row.project_id for row in mapper.classes}
    if thresholds.keys() - classes.keys():
        raise ValueError(f"Unknown classes in confidence config: {thresholds.keys() - classes.keys()}")
    return ConfidencePolicy(probability(data.get("global_threshold")),
                            {classes[name]: probability(value) for name, value in thresholds.items()})


def load_policy(path: Path, mapper: TaxonomyMapper) -> ConfidencePolicy:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return parse_policy(data.get("confidence") if isinstance(data, dict) else None, mapper)
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: {error}") from error
