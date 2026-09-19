"""Subject-level stratified cross-validation, shared by every selection stage.

This module exists because cross-validation here is not a stage — it is the
measuring instrument. Stages 2 (architecture), 3 (size x augmentation),
4 (TOPSIS/VIKOR), 5 (hyperparameters) and 6 (the reported CV) all score through
here, so they are all scored the same way and none of them can reach the test
partition by accident.

Three invariants this module enforces rather than assumes:

  1. **Folds split subjects, never images.** A subject's 22 projections are not
     22 independent samples; splitting them across a fold boundary leaks.
  2. **The test partition is unreachable.** `collect_subjects` is called with
     ("train", "val") only, and `describe()` asserts no test subject appears in
     any fold. The final evaluation reads test directly, once, in stage 7.
  3. **Enumeration is sorted and the seed is fixed**, so the same corpus gives
     the same folds on any machine.

Fold directories are built from symlinks rather than copies: five folds of the
corpus is ~3.7 GB of duplicated PNGs otherwise, and the source tree is read-only.
Pass link=False to copy instead.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from protocol import dataset as ds
from protocol import paths

# Which task the fold tree is built for.
QUATERNARY = "quaternary"   # Cranio_Feminino / Cranio_Masculino / Pelve_Feminina / Pelve_Masculina
BINARY = "binary"           # Feminino / Masculino, region collapsed


@dataclass
class Fold:
    """One fold: which subjects train, which are held out for scoring."""

    index: int
    train_subjects: np.ndarray
    train_sexes: np.ndarray
    val_subjects: np.ndarray
    val_sexes: np.ndarray
    root: Path | None = field(default=None, compare=False)

    @property
    def name(self) -> str:
        return f"fold_{self.index}"

    def counts(self) -> dict:
        return {
            "train_subjects": len(self.train_subjects),
            "val_subjects": len(self.val_subjects),
            "train_F": int((self.train_sexes == "Feminino").sum()),
            "train_M": int((self.train_sexes == "Masculino").sum()),
            "val_F": int((self.val_sexes == "Feminino").sum()),
            "val_M": int((self.val_sexes == "Masculino").sum()),
        }


def make_folds(dataset_path: Path | None = None, k: int = 5, seed: int | None = None) -> list[Fold]:
    """Partition the train+val pool into k subject-level folds, stratified by sex.

    Stratifying on sex keeps the female proportion identical in every fold, which
    is what lets fold-to-fold variation be attributed to *which* female subjects
    a fold received rather than to how many.
    """
    dataset_path = dataset_path or paths.data()
    seed = paths.seed() if seed is None else seed

    subjects, sexes = ds.collect_subjects(dataset_path, splits=("train", "val"))

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []
    for i, (train_idx, val_idx) in enumerate(skf.split(subjects, sexes), start=1):
        folds.append(
            Fold(
                index=i,
                train_subjects=subjects[train_idx],
                train_sexes=sexes[train_idx],
                val_subjects=subjects[val_idx],
                val_sexes=sexes[val_idx],
            )
        )
    return folds


def _class_of(sex: str, region: str, task: str) -> str | None:
    if task == BINARY:
        return sex if sex in ds.SEXES else None
    return ds.CLASS_MAP.get((sex, region))


def _class_names(task: str) -> list[str]:
    return ds.BINARY_CLASS_NAMES if task == BINARY else ds.CLASS_NAMES


def materialize(fold: Fold, work_dir: Path, task: str = QUATERNARY, link: bool = True) -> Path:
    """Build the flat class-directory tree Ultralytics expects for one fold.

        <work_dir>/<fold.name>/{train,val}/<class>/<subject><suffix>_<file>.png

    Returns the fold root. Any existing tree at that path is removed first, so a
    re-run never mixes two folds' images — a failure mode that is silent and
    catastrophic, since it looks like unusually good accuracy.
    """
    root = work_dir / fold.name
    if root.exists():
        shutil.rmtree(root)

    names = _class_names(task)
    for split in ("train", "val"):
        for cls in names:
            (root / split / cls).mkdir(parents=True, exist_ok=True)

    for split, subjects, sexes in (
        ("train", fold.train_subjects, fold.train_sexes),
        ("val", fold.val_subjects, fold.val_sexes),
    ):
        for subject_dir, sex in zip(subjects, sexes):
            for region, suffix, image in ds.iter_images(subject_dir):
                cls = _class_of(sex, region, task)
                if cls is None:
                    continue
                # The binary task collapses two regions into one class, so the
                # region suffix alone would not keep skull and pelvis filenames
                # distinct for the same subject.
                prefix = suffix if task == QUATERNARY else f"{suffix}-{region}"
                dest = root / split / cls / ds.flat_filename(subject_dir.name, prefix, image.name)
                if link:
                    dest.symlink_to(image.resolve())
                else:
                    shutil.copy(image, dest)

    fold.root = root
    return root


def cleanup(fold: Fold) -> None:
    """Remove a materialized fold tree."""
    if fold.root and fold.root.exists():
        shutil.rmtree(fold.root, ignore_errors=True)


def verify_no_test_leakage(dataset_path: Path | None = None, folds: list[Fold] | None = None) -> dict:
    """Assert that no test subject appears anywhere in the fold pool.

    Checks by subject *directory path*. Identity is verified against the
    provenance table's PatientID column, which is private (IML_PRIVATE), when the
    corpus is built.
    """
    dataset_path = dataset_path or paths.data()
    folds = folds or make_folds(dataset_path)

    test_subjects, _ = ds.collect_subjects(dataset_path, splits=("test",))
    test_names = {p.name for p in test_subjects}

    pool_names: set[str] = set()
    for fold in folds:
        pool_names |= {p.name for p in fold.train_subjects}
        pool_names |= {p.name for p in fold.val_subjects}

    overlap = sorted(test_names & pool_names)
    if overlap:
        raise ds.CorpusError(
            f"{len(overlap)} test subject(s) present in the cross-validation pool: {overlap}"
        )

    # Every pool subject must be held out exactly once across the k folds.
    held_out: dict[str, int] = {}
    for fold in folds:
        for p in fold.val_subjects:
            held_out[p.name] = held_out.get(p.name, 0) + 1
    wrong = {name: n for name, n in held_out.items() if n != 1}
    if wrong:
        raise ds.CorpusError(f"Subjects not held out exactly once: {wrong}")

    return {
        "pool_subjects": len(pool_names),
        "test_subjects": len(test_names),
        "overlap": overlap,
        "each_held_out_once": True,
    }


def describe(dataset_path: Path | None = None, k: int = 5, seed: int | None = None) -> dict:
    """Full description of the fold structure, for preflight verification."""
    dataset_path = dataset_path or paths.data()
    folds = make_folds(dataset_path, k=k, seed=seed)
    return {
        "dataset": str(dataset_path),
        "seed": paths.seed() if seed is None else seed,
        "k": k,
        "corpus": ds.describe(dataset_path),
        "leakage": verify_no_test_leakage(dataset_path, folds),
        "folds": {f.name: f.counts() for f in folds},
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect the cross-validation fold structure.")
    parser.add_argument("--describe", action="store_true", help="print folds and leakage checks")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--json", type=Path, default=None, help="also write the description here")
    args = parser.parse_args()

    info = describe(k=args.k, seed=args.seed)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    pool = info["leakage"]["pool_subjects"]
    print(f"\nVERDICT: {pool} pool subjects, {info['leakage']['test_subjects']} test subjects, "
          f"no overlap, each held out exactly once.")
