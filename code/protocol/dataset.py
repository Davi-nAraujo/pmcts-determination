"""Corpus conventions: classes, regions, subjects.

The directory structure *is* the annotation. Sex comes from the folder a subject
sits in, region from the folder below it, and the subject label carries the
identity. Nothing is read from DICOM metadata at this stage: `PatientSex` is
`O` or empty for most of the archive.

Data labels stay in Portuguese (`Feminino`/`Masculino`, `Crânio`/`Pelve`)
because they are the corpus's identifiers: they appear in every path and in
the manifests.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# The four classes of the quaternary task, in the order YOLO will index them
# (alphabetical, which is what ImageFolder-style loaders produce).
CLASS_NAMES = [
    "Cranio_Feminino",
    "Cranio_Masculino",
    "Pelve_Feminina",
    "Pelve_Masculina",
]

# (sex folder, region base) -> class directory name
CLASS_MAP = {
    ("Feminino", "Crânio"): "Cranio_Feminino",
    ("Masculino", "Crânio"): "Cranio_Masculino",
    ("Feminino", "Pelve"): "Pelve_Feminina",
    ("Masculino", "Pelve"): "Pelve_Masculina",
}

# The binary task collapses region, keeping only sex.
BINARY_CLASS_NAMES = ["Feminino", "Masculino"]

KNOWN_REGIONS = {"Crânio", "Pelve"}
SEXES = ("Feminino", "Masculino")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class CorpusError(RuntimeError):
    """Raised when the corpus violates an assumption the pipeline depends on."""


def validate_subject_id(subject_id: str) -> None:
    """Reject subject IDs containing an underscore.

    Case-level evaluation groups projections by the first underscore-separated
    token of the filename (`eval.py`), and the flattened filename is
    `<subject><region_suffix>_<original>.png`. A subject whose own ID contains
    an underscore therefore splits into two cases silently, and the patient-level
    accuracy is computed over the wrong denominator.

    A qualified subject ID uses a space instead (`12F A`), which survives the
    split intact.
    """
    if "_" in subject_id:
        raise CorpusError(
            f"Subject ID {subject_id!r} contains '_'. Case grouping splits on the "
            f"first '_', so this subject would be counted as two cases. "
            f"Use a space instead (e.g. '12F A')."
        )


def normalize_region(region_name: str) -> tuple[str, str] | None:
    """Split a region directory name into (base, numeric suffix).

    A second acquisition stored alongside the first would appear as `Crânio_2`.
    The suffix is kept so the caller can avoid filename collisions while still
    mapping to the correct class from the base name.

        'Crânio'   -> ('Crânio', '')
        'Crânio_2' -> ('Crânio', '_2')
        'Outro'    -> None
    """
    for base in KNOWN_REGIONS:
        if region_name == base:
            return (base, "")
        match = re.match(rf"^{re.escape(base)}(_\d+)$", region_name)
        if match:
            return (base, match.group(1))
    return None


def collect_subjects(dataset_path: Path, splits=("train", "val")):
    """Gather every subject folder in the given splits into one pool.

    The corpus ships pre-split into train/val/test. Cross-validation repartitions
    train+val itself, so both are merged here; `test` is deliberately not in the
    default, and no stage before the final evaluation may pass it.

    Enumeration is sorted at every level. StratifiedKFold consumes the array in
    the order built here, so an unsorted `iterdir()` would hand a reader on
    another machine different folds from the same seed.

    Returns (subject_dirs, sexes) as numpy arrays of equal length.
    """
    subject_dirs: list[Path] = []
    sexes: list[str] = []

    for split in splits:
        split_dir = dataset_path / split
        if not split_dir.exists():
            continue
        for sex in sorted(d.name for d in split_dir.iterdir() if d.is_dir()):
            for subject_dir in sorted((split_dir / sex).iterdir()):
                if not subject_dir.is_dir():
                    continue
                validate_subject_id(subject_dir.name)
                subject_dirs.append(subject_dir)
                sexes.append(sex)

    if not subject_dirs:
        raise CorpusError(f"No subjects found under {dataset_path} in splits {splits}")

    return np.array(subject_dirs, dtype=object), np.array(sexes)


def iter_images(subject_dir: Path):
    """Yield (region_base, region_suffix, image_path) for one subject.

    Region directories that match no known region are skipped, which is how
    stray directories in the tree stay harmless.
    """
    for region_dir in sorted(subject_dir.iterdir()):
        if not region_dir.is_dir():
            continue
        parsed = normalize_region(region_dir.name)
        if parsed is None:
            continue
        base, suffix = parsed
        for image in sorted(region_dir.rglob("*")):
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                yield base, suffix, image


def flat_filename(subject_id: str, region_suffix: str, original: str) -> str:
    """Name an image in a flattened class directory.

    The subject prefix both prevents collisions (1,667 filenames repeat across
    the archive) and carries the case identity that evaluation groups on.
    """
    return f"{subject_id}{region_suffix}_{original}"


def case_id(filename: str) -> str:
    """Recover the subject ID from a flattened filename.

    Mirrors `eval.py`'s grouping exactly, so that any change here is a change
    there too.
    """
    return filename.split("_")[0]


def describe(dataset_path: Path) -> dict:
    """Census of the corpus: subjects, images and sex balance per split."""
    summary = {}
    for split in ("train", "val", "test"):
        split_dir = dataset_path / split
        if not split_dir.exists():
            continue
        subjects, sexes = collect_subjects(dataset_path, splits=(split,))
        images = sum(1 for s in subjects for _ in iter_images(s))
        summary[split] = {
            "subjects": len(subjects),
            "images": images,
            "F": int((sexes == "Feminino").sum()),
            "M": int((sexes == "Masculino").sum()),
        }
    return summary


if __name__ == "__main__":
    import json
    from protocol import paths

    print(json.dumps(describe(paths.data()), indent=2, ensure_ascii=False))
