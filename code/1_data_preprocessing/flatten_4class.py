"""Flatten a corpus split into the class-directory layout Ultralytics reads.

    <dest>/<class>/<subject><region_suffix>_<original>.png

Cross-validation does NOT use this: `protocol/cv_harness.py` materialises its own
per-fold trees. This exists for the single held-out evaluation in stage 7, and
for anything that needs a plain flat view of one split.

Usage:
    python flatten_4class.py --split test --dest work/test_4class
    python flatten_4class.py --split test --task binary --dest work/test_2class
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from protocol import cv_harness as cv
from protocol import dataset as ds
from protocol import paths


def flatten(
    dataset_path: Path,
    split: str,
    dest: Path,
    task: str = cv.QUATERNARY,
    link: bool = True,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    """Build the flat tree. Returns per-class image counts."""
    subjects, sexes = ds.collect_subjects(dataset_path, splits=(split,))

    class_names = ds.BINARY_CLASS_NAMES if task == cv.BINARY else ds.CLASS_NAMES
    counts = {name: 0 for name in class_names}

    if dest.exists() and not dry_run:
        if not force:
            raise SystemExit(
                f"Destination already exists: {dest}\n"
                f"Pass --force to replace it."
            )
        shutil.rmtree(dest)

    if not dry_run:
        for name in class_names:
            (dest / name).mkdir(parents=True, exist_ok=True)

    for subject_dir, sex in zip(subjects, sexes):
        for region, suffix, image in ds.iter_images(subject_dir):
            cls = sex if task == cv.BINARY else ds.CLASS_MAP.get((sex, region))
            if cls is None:
                continue
            # In the binary task both regions share a class, so the region must
            # enter the filename or the two would collide for the same subject.
            prefix = suffix if task == cv.QUATERNARY else f"{suffix}-{region}"
            if not dry_run:
                target = dest / cls / ds.flat_filename(subject_dir.name, prefix, image.name)
                if link:
                    target.symlink_to(image.resolve())
                else:
                    shutil.copy(image, target)
            counts[cls] += 1

    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--task", default=cv.QUATERNARY, choices=[cv.QUATERNARY, cv.BINARY])
    parser.add_argument("--source", type=Path, default=None, help="corpus root (default: IML_DATA)")
    parser.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    parser.add_argument("--force", action="store_true", help="replace an existing destination")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source = args.source or paths.data()
    counts = flatten(
        source,
        split=args.split,
        dest=args.dest,
        task=args.task,
        link=not args.copy,
        force=args.force,
        dry_run=args.dry_run,
    )

    total = sum(counts.values())
    print(f"{'(dry run) ' if args.dry_run else ''}{source} [{args.split}] -> {args.dest}")
    for name, n in counts.items():
        print(f"  {name:20s} {n:5d}")
    print(f"  {'TOTAL':20s} {total:5d}")

    n_cases = sum(1 for _ in ds.collect_subjects(source, splits=(args.split,))[0])
    print(f"  {n_cases} subjects")
    return 0


if __name__ == "__main__":
    sys.exit(main())
