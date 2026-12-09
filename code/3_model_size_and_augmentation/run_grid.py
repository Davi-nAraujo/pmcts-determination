"""Stage 3 — model scale x augmentation policy x class formulation (Section IV-B).

This is the protocol the revised article reports (Tables 6-8, Fig. 4). Each of
the 18 cells is trained on the fixed TRAINING partition, early-stopped on the
VALIDATION partition, and its best-validation checkpoint is evaluated once on
the TEST partition at the image level:

    up to 300 epochs, patience 100, 224 x 224 px, batch 32,
    Ultralytics' automatic optimizer selection (no optimizer is named).

This stage, and the ranking of stage 4 built on it, are the only selection steps
that read the test partition (article, Sections III-E and IV-B).

The nested corpus (split/Sex/Subject/Region/*.png) is flattened per run into the
layout Ultralytics expects for the chosen formulation: binary (sex) or
quaternary (sex x region). The flattened tree lives under $IML_WORK and is
deleted after the run.

An earlier cross-validated run of the same grid, made under the original plan and
superseded, is not part of this release (repository history, commit aadfa86).

    python code/3_model_size_and_augmentation/run_grid.py --full
    python code/3_model_size_and_augmentation/run_grid.py --scales nano --conditions augyolo --tasks quaternary
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from protocol import paths, runner, units

sys.path.insert(0, str(Path(__file__).resolve().parent))

STAGE = 3

SCALES = {
    "nano": "yolo26n-cls.pt",
    "small": "yolo26s-cls.pt",
    "medium": "yolo26m-cls.pt",
}

CONDITIONS = {
    "onlyours": {"offline": True, "online": False},   # custom (Albumentations, offline)
    "augyolo": {"offline": False, "online": True},    # Ultralytics default (online)
    "bothaug": {"offline": True, "online": True},     # hybrid
}
assert list(SCALES) == units.SCALES and list(CONDITIONS) == units.CONDITIONS

ONLINE_OFF = {
    "scale": 0.0,
    "fliplr": 0.0,
    "flipud": 0.0,
    "erasing": 0.0,
    "auto_augment": None,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
}


def hyp_for(condition: str) -> dict:
    hyp = dict(runner.load_hyp())
    if not CONDITIONS[condition]["online"]:
        hyp.update(ONLINE_OFF)
    return hyp


def flatten_split(source_split: Path, target_split: Path, task: str) -> None:
    """Map split/Sex/Subject/Region/*.png to split/Class/*.png with symlinks."""
    target_split.mkdir(parents=True, exist_ok=True)
    for sex_dir in sorted(d for d in source_split.iterdir() if d.is_dir()):
        for subject_dir in sorted(d for d in sex_dir.iterdir() if d.is_dir()):
            for region_dir in sorted(d for d in subject_dir.iterdir() if d.is_dir()):
                class_name = sex_dir.name if task == "binary" else f"{sex_dir.name}_{region_dir.name}"
                class_dir = target_split / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
                for img in sorted(region_dir.iterdir()):
                    if img.is_file():
                        # Prefix the subject ID so file names cannot collide across subjects.
                        link = class_dir / f"{subject_dir.name}_{img.name}"
                        if not link.exists():
                            link.symlink_to(img.resolve())


def prepare_dataset(base_dataset: Path, work_dir: Path, condition: str, task: str,
                    n_aug: int, seed: int) -> Path:
    """Flatten val/test as links; flatten (and, if offline, augment) train."""
    dataset_dir = work_dir / f"dataset_{condition}"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for split in ("val", "test"):
        if (base_dataset / split).exists():
            flatten_split(base_dataset / split, dataset_dir / split, task)

    train_source = base_dataset / "train"
    if CONDITIONS[condition]["offline"]:
        train_plain = work_dir / "train_plain_tmp"
        if train_plain.exists():
            shutil.rmtree(train_plain)
        flatten_split(train_source, train_plain, task)

        from augment import augment_tree
        manifest = augment_tree(train_plain, dataset_dir / "train", n_aug=n_aug, seed=seed)
        shutil.rmtree(train_plain)
        print(f"    [offline augmentation] {manifest['total_originals']} -> "
              f"{manifest['total_images']} training images ({manifest['expansion_factor']}x)")
    else:
        flatten_split(train_source, dataset_dir / "train", task)
        print("    [offline augmentation] off; training split linked as is.")

    return dataset_dir


def run_cell(scale: str, condition: str, task: str, args) -> dict:
    """Train one cell on the fixed split and evaluate it on the test partition."""
    name = units.grid_cell(scale, condition, task)
    unit_dir = units.begin_unit(STAGE, name)
    print(f"\n--- {name} ---")

    work_dir = paths.work(f"stage3_fixed_split/{name}")
    dataset_path = prepare_dataset(paths.data(), work_dir, condition, task, args.n_aug, args.seed)

    model = YOLO(str(paths.model(SCALES[scale])))
    model.train(
        data=str(dataset_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        project=str(unit_dir),
        name="train_run",
        seed=args.seed,
        **hyp_for(condition),
    )

    print(f"\n    Evaluating {name} on the TEST partition...")
    metrics = model.val(data=str(dataset_path), split="test")

    # Ultralytics stores the classification confusion matrix as [predicted, true].
    # Transpose it to [true, predicted] so that row sums are class supports. (Without
    # this, precision and recall come out swapped; the compiled inputs of stage 4
    # were corrected for exactly that, see rank_mcdm_test.py.)
    cm = np.asarray(metrics.confusion_matrix.matrix).T

    hits = int(np.trace(cm))
    total = int(cm.sum())
    true_totals = cm.sum(axis=1)
    pred_totals = cm.sum(axis=0)
    cm_norm = cm / (true_totals[:, np.newaxis] + 1e-15)

    class_names = metrics.names if hasattr(metrics, "names") else {i: f"class_{i}" for i in range(cm.shape[0])}
    per_class, precisions, recalls, f1s = {}, [], [], []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        p = tp / pred_totals[i] if pred_totals[i] > 0 else 0.0
        r = tp / true_totals[i] if true_totals[i] > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_class[class_names[i]] = {"precision": float(p), "recall": float(r), "f1": float(f1)}
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    row = {
        "cell": name,
        "scale": scale,
        "condition": condition,
        "task": task,
        "evaluated_on": "test partition, image level",
        "test_correct": hits,
        "test_misses": total - hits,
        "test_total": total,
        "test_accuracy": hits / total if total else 0.0,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix_absolute": cm.tolist(),        # rows = true, columns = predicted
        "confusion_matrix_normalized": cm_norm.tolist(),
    }
    units.write_unit(STAGE, name, row, {
        "protocol": "fixed split: train on train, early stop on val, evaluate on test",
        "epochs": args.epochs, "patience": args.patience, "batch": args.batch,
        "imgsz": args.imgsz, "optimizer": "auto", "seed": args.seed,
        "n_aug": args.n_aug,
        "offline_augmentation": CONDITIONS[condition]["offline"],
        "online_augmentation": CONDITIONS[condition]["online"],
    })
    print(f"  -> test accuracy {row['test_accuracy']:.4f} ({hits}/{total})")

    shutil.rmtree(work_dir, ignore_errors=True)   # the flattened tree is reproducible
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scales", nargs="+", choices=list(SCALES), default=list(SCALES))
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--tasks", nargs="+", choices=["quaternary", "binary"], default=["quaternary"])
    parser.add_argument("--full", action="store_true", help="both formulations (the full 18-cell grid)")
    parser.add_argument("--n-aug", type=int, default=4, help="offline copies per training image")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--seed", type=int, default=paths.seed())
    parser.add_argument("--smoke", action="store_true", help="2 epochs, to check the pipeline")
    args = parser.parse_args()

    if args.full:
        args.tasks = ["quaternary", "binary"]
    if args.smoke:
        args.epochs = 2

    cells = [(s, c, t) for t in args.tasks for c in args.conditions for s in args.scales]
    print(f"Training {len(cells)} cell(s) on the fixed split, evaluated on the test partition.")
    for s, c, t in cells:
        run_cell(s, c, t, args)

    print("\nThen compile the test metrics and rank them (stage 4):")
    print("    python code/4_topsis_vikor_selection/rank_mcdm_test.py --task quaternary")
    print("    python code/4_topsis_vikor_selection/rank_mcdm_test.py --task binary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
