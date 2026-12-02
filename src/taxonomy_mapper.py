"""Read and validate the BDD100K / COCO project taxonomy."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml"


class TaxonomyConfigError(ValueError):
    """The taxonomy cannot be used because its configuration is invalid."""


class MappingStatus(StrEnum):
    MAPPED = "MAPPED"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    UNKNOWN = "UNKNOWN"
    INVALID = "INVALID"


@dataclass(frozen=True)
class ClassMapping:
    project_id: int
    bdd_name: str
    model_name: str
    model_id: int


@dataclass(frozen=True)
class MappingResult:
    status: MappingStatus
    entry: ClassMapping | None = None

    @property
    def project_id(self) -> int | None:
        return self.entry.project_id if self.entry is not None else None


_INVALID = MappingResult(MappingStatus.INVALID)
_UNKNOWN = MappingResult(MappingStatus.UNKNOWN)
_OUT_OF_SCOPE = MappingResult(MappingStatus.OUT_OF_SCOPE)


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in keys:
                raise TaxonomyConfigError(f"Duplicate YAML key {key!r} at {key_node.start_mark}")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _valid_id(value: object) -> bool:
    return type(value) is int and value >= 0


def _valid_name(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value.strip() == value


def _require_fields(value: object, fields: set[str], location: str) -> None:
    if not isinstance(value, dict) or value.keys() != fields:
        raise TaxonomyConfigError(f"{location} must contain exactly these fields: {', '.join(sorted(fields))}")


def _require_names(value: object, location: str) -> None:
    if not isinstance(value, list) or any(not _valid_name(name) for name in value):
        raise TaxonomyConfigError(f"{location} must be a list of nonempty, unpadded names")
    if len(set(value)) != len(value):
        raise TaxonomyConfigError(f"Duplicate class name in {location}")


class TaxonomyMapper:
    """Look up each source in constant time and recover both sources by Project ID."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG):
        path = Path(config_path)
        try:
            with path.open(encoding="utf-8") as source:
                config = yaml.load(source, Loader=_UniqueKeyLoader)
            self._load_config(config)
        except (TaxonomyConfigError, yaml.YAMLError, TypeError, UnicodeError) as error:
            raise TaxonomyConfigError(f"{path}: {error}") from error

    def _load_config(self, config: object) -> None:
        metadata = {"taxonomy_version", "source_dataset", "model_family", "model_taxonomy", "task"}
        fields = metadata | {"project_class_count", "model_class_count", "classes",
                             "out_of_scope", "model_out_of_scope", "policy"}
        _require_fields(config, fields, "Taxonomy")
        for key in sorted(metadata):
            if not _valid_name(config[key]):
                raise TaxonomyConfigError(f"{key} must be a nonempty string")
        if config["task"] != "detection":
            raise TaxonomyConfigError("task must be detection")
        self.metadata = MappingProxyType({key: config[key] for key in sorted(metadata)})

        classes = config["classes"]
        if not isinstance(classes, list) or not classes:
            raise TaxonomyConfigError("classes must be a nonempty list")
        by_project, by_bdd, by_model_id, by_model_name = {}, {}, {}, {}
        for index, row in enumerate(classes):
            location = f"classes[{index}]"
            _require_fields(row, {"project_id", "bdd_name", "model_name", "model_id"}, location)
            entry = ClassMapping(**row)
            if not (_valid_id(entry.project_id) and _valid_id(entry.model_id)):
                raise TaxonomyConfigError(f"{location} IDs must be nonnegative integers")
            if not (_valid_name(entry.bdd_name) and _valid_name(entry.model_name)):
                raise TaxonomyConfigError(f"{location} names must be nonempty, unpadded strings")
            result = MappingResult(MappingStatus.MAPPED, entry)
            for field, lookup in (("project_id", by_project), ("bdd_name", by_bdd),
                                  ("model_id", by_model_id), ("model_name", by_model_name)):
                key = getattr(entry, field)
                if key in lookup:
                    raise TaxonomyConfigError(f"Duplicate {field}: {key!r}")
                lookup[key] = result

        bdd_out_of_scope = config["out_of_scope"]
        _require_names(bdd_out_of_scope, "out_of_scope")
        if by_bdd.keys() & set(bdd_out_of_scope):
            raise TaxonomyConfigError("A BDD100K class cannot be mapped and out of scope")
        by_bdd.update(dict.fromkeys(bdd_out_of_scope, _OUT_OF_SCOPE))

        model_out_of_scope = config["model_out_of_scope"]
        if not isinstance(model_out_of_scope, dict):
            raise TaxonomyConfigError("model_out_of_scope must be a mapping of Model ID to name")
        model_names = {model_id: result.entry.model_name for model_id, result in by_model_id.items()}
        for model_id, name in model_out_of_scope.items():
            if not (_valid_id(model_id) and _valid_name(name)):
                raise TaxonomyConfigError("model_out_of_scope IDs or names are invalid")
            if model_id in by_model_id:
                raise TaxonomyConfigError(f"Duplicate model_id: {model_id}")
            if name in by_model_name:
                raise TaxonomyConfigError(f"Duplicate model_name: {name!r}")
            by_model_id[model_id] = by_model_name[name] = _OUT_OF_SCOPE
            model_names[model_id] = name

        for key, ids in (("project_class_count", by_project), ("model_class_count", by_model_id)):
            count = config[key]
            if not _valid_id(count) or len(ids) != count or ids.keys() != set(range(count)):
                raise TaxonomyConfigError(f"{key} must match a contiguous set of IDs starting at zero")

        policy = config["policy"]
        flags = {"preserve_raw_labels", "keep_all_images", "filter_other_model_classes"}
        ignore_field = "person_evaluation_ignore_bdd_classes"
        _require_fields(policy, flags | {ignore_field}, "policy")
        if any(policy[key] is not True for key in flags):
            raise TaxonomyConfigError("All taxonomy policy flags must be true")
        ignore_classes = policy[ignore_field]
        _require_names(ignore_classes, f"policy.{ignore_field}")
        if not ignore_classes or not set(ignore_classes).issubset(bdd_out_of_scope):
            raise TaxonomyConfigError("person ignore classes must be listed in out_of_scope")

        self._by_project = by_project
        self._by_bdd = by_bdd
        self._by_model_id = by_model_id
        self._by_model_name = by_model_name
        self.classes = tuple(by_project[key].entry for key in sorted(by_project))
        self.bdd_out_of_scope = tuple(bdd_out_of_scope)
        self.model_names = MappingProxyType(model_names)
        self.policy = MappingProxyType({**policy, ignore_field: tuple(ignore_classes)})

    def map_bdd(self, name: object) -> MappingResult:
        """Return the mapping status and any Project ID for a BDD100K name."""
        return self._by_bdd.get(name, _UNKNOWN) if _valid_name(name) else _INVALID

    def map_coco(self, class_id_or_name: object) -> MappingResult:
        """Map an Ultralytics COCO index or an exact COCO class name."""
        if _valid_id(class_id_or_name):
            return self._by_model_id.get(class_id_or_name, _UNKNOWN)
        if _valid_name(class_id_or_name):
            return self._by_model_name.get(class_id_or_name, _UNKNOWN)
        return _INVALID

    def project_to_sources(self, project_id: int) -> ClassMapping:
        """Return both source labels and the COCO index for a Project ID."""
        if not _valid_id(project_id):
            raise ValueError("Project ID must be a nonnegative integer")
        return self._by_project[project_id].entry

    def validate_model_names(self, names: Mapping[int, str] | list[str]) -> list[str]:
        """Return discrepancies between configured COCO classes and model.names."""
        if isinstance(names, list):
            names = dict(enumerate(names))
        if not isinstance(names, Mapping) or any(not _valid_id(key) for key in names):
            return ["model.names must be a list or a mapping with nonnegative integer IDs"]
        errors = [
            f"Model ID {key}: expected {expected!r}, got {names.get(key)!r}"
            for key, expected in sorted(self.model_names.items())
            if names.get(key) != expected
        ]
        errors.extend(f"Unexpected Model ID {key}: {names[key]!r}" for key in sorted(names.keys() - self.model_names.keys()))
        return errors
