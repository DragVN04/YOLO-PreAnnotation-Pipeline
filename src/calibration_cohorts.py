"""Build and verify disjoint BDD100K calibration and validation cohorts."""

from hashlib import file_digest
from pathlib import Path
from random import Random

from src.evaluation_io import display_path, image_label_names, staged_output, write_json


def image_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require_disjoint(calibration: list[str], validation: list[str]) -> None:
    """Reject overlapping BDD100K IDs, including case or extension variants."""
    overlap = {Path(name).stem.casefold() for name in calibration} & {
        Path(name).stem.casefold() for name in validation
    }
    if overlap:
        raise ValueError(f"Calibration and validation images overlap: {', '.join(sorted(overlap)[:10])}")


def require_distinct_content(calibration: dict[str, str], validation: dict[str, str]) -> None:
    overlap = set(calibration.values()) & set(validation.values())
    if overlap:
        names = [name for name, digest in validation.items() if digest in overlap]
        raise ValueError(f"Validation images duplicate calibration content: {', '.join(names[:10])}")


def make_cohorts(summary: dict, source: Path, output: Path, count: int, seed: int) -> None:
    """Publish names and hashes without considering labels or prediction quality."""
    if count < 1:
        raise ValueError("Validation needs at least one image")
    calibration = [row["image"] for row in summary["images"]]
    image_label_names(calibration)
    hashes = {name: image_digest(source / name) for name in calibration}
    calibration_stems = {Path(name).stem.casefold() for name in calibration}
    remaining = sorted(path.name for path in source.iterdir() if path.is_file()
                       and path.suffix.lower() in {".jpg", ".jpeg"} and path.stem.casefold() not in calibration_stems)
    Random(seed).shuffle(remaining)
    used = set(hashes.values())
    validation = {}
    for name in remaining:
        digest = image_digest(source / name)
        if digest not in used:
            validation[name] = digest
            used.add(digest)
        if len(validation) == count:
            break
    if len(validation) != count:
        raise ValueError(f"Only {len(validation)} independent images available, expected {count}")
    # Sort the selected subset to mirror the baseline inference order.
    validation = dict(sorted(validation.items()))
    require_disjoint(calibration, list(validation))
    image_label_names(list(validation))
    with staged_output(output, source) as stage:
        (stage / "calibration_images.txt").write_text("\n".join(calibration) + "\n", encoding="utf-8")
        (stage / "validation_images.txt").write_text("\n".join(validation) + "\n", encoding="utf-8")
        write_json(stage / "cohorts.json", {
            "source": display_path(source), "validation_seed": seed,
            "validation_selection": "seeded shuffle of sorted remaining JPG files, excluding matching IDs and hashes",
            "calibration_sha256": hashes, "validation_sha256": validation,
        })
