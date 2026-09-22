"""Stage 3 — model size x augmentation policy, and binary vs quaternary.

Produces Figure 4 and Table 3, and the decision matrix that stage 4 ranks.

Each augmentation condition is an explicit, named object, the augmented tree is
built per fold from that fold's own training subjects, and the configuration is
written next to the result:

    onlyours  offline Albumentations only   — Ultralytics' online augmentation disabled
    augyolo   Ultralytics online only       — no offline augmentation
    bothaug   hybrid                        — offline expansion, then online on top

Augmentation is applied to a fold's TRAINING images only. The held-out fold is
never augmented.

All three scales start from the same kind of checkpoint — Ultralytics'
ImageNet-pretrained classification weights, `yolo26{n,s,m}-cls.pt` — so the
size comparison compares sizes and nothing else. The nano checkpoint is the one
stages 5-7 then train.

Each cell (scale x condition x task) is one unit of work (protocol/units.py),
written to results/3_model_size_and_augmentation/<cell>/. The grid table is
built afterwards from all units by `protocol/aggregate.py`.

    python code/3_model_size_and_augmentation/run_grid.py --scales nano --conditions augyolo
    python code/3_model_size_and_augmentation/run_grid.py --full
    python code/3_model_size_and_augmentation/run_grid.py --scales nano --conditions bothaug --smoke
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from protocol import cv_harness as cv
from protocol import cv_run, paths, runner, units

sys.path.insert(0, str(Path(__file__).resolve().parent))

STAGE = 3

SCALES = {
    "nano": "yolo26n-cls.pt",
    "small": "yolo26s-cls.pt",
    "medium": "yolo26m-cls.pt",
}

CONDITIONS = {
    "onlyours": {"offline": True, "online": False},
    "augyolo": {"offline": False, "online": True},
    "bothaug": {"offline": True, "online": True},
}
assert list(SCALES) == units.SCALES and list(CONDITIONS) == units.CONDITIONS

# Every transform Ultralytics' ClassificationDataset reads, at its identity
# value. Listing them explicitly is the point: zeroing parameters a classifier
# never applies (mosaic, translate, ...) would disable nothing.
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


def augmenting_preparer(condition: str, n_aug: int, seed: int):
    """The `prepare` hook for cv_run: materialise a fold, then augment its train split."""

    def prepare(fold, work: Path, task: str) -> Path:
        from augment import augment_tree

        plain = cv.materialize(fold, work, task=task)
        augmented = work / f"{fold.name}_{condition}"
        if augmented.exists():
            shutil.rmtree(augmented)
        (augmented / "val").mkdir(parents=True, exist_ok=True)

        manifest = augment_tree(plain / "train", augmented / "train", n_aug=n_aug, seed=seed)
        # The held-out split is never augmented.
        for class_dir in sorted(d for d in (plain / "val").iterdir() if d.is_dir()):
            target = augmented / "val" / class_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for image in class_dir.iterdir():
                (target / image.name).symlink_to(image.resolve())

        print(f"    offline augmentation: {manifest['total_originals']} -> "
              f"{manifest['total_images']} train images ({manifest['expansion_factor']}x)")
        return augmented

    return prepare


def run_cell(scale: str, condition: str, task: str, args, folds) -> dict:
    """One grid cell: five folds of one (scale, condition, task) combination."""
    name = units.grid_cell(scale, condition, task)
    unit = units.begin_unit(STAGE, name)
    print(f"\n--- {name} ---")

    config = runner.TrainConfig(
        model=SCALES[scale], epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        patience=args.patience, seed=args.seed, hyp=hyp_for(condition),
    )
    prepare = (augmenting_preparer(condition, args.n_aug, args.seed)
               if CONDITIONS[condition]["offline"] else None)
    result = cv_run.run_cv(config, unit, task=task, folds=folds,
                           resume=not args.no_resume, prepare=prepare)
    summary = result.summary()
    cases = summary["out_of_fold_case_level"]
    images = summary["out_of_fold_image_level"]

    row = {
        "cell": name,
        "scale": scale,
        "condition": condition,
        "task": task,
        "folds_run": [f.index for f in folds],
        "oof_case_macro_f1": cases["macro_f1"],
        "oof_case_macro_f1_ci95": cases["macro_f1_ci95"],
        "oof_case_accuracy": cases["accuracy"],
        "oof_case_accuracy_ci95": cases["accuracy_ci95"],
        "oof_correct": cases["correct"],
        "oof_total": cases["total"],
        "oof_image_accuracy": images["accuracy"],
        "oof_image_macro_f1": images["macro_f1"],
        # Stage 4's decision matrix is built from these, per class and overall.
        "per_class": {k: {"precision": v["precision"], "recall": v["recall"], "f1": v["f1"]}
                      for k, v in cases["per_class"].items()},
        "macro_precision": cases["macro_precision"],
        "macro_recall": cases["macro_recall"],
    }
    units.write_unit(STAGE, name, row, {**summary, "n_aug": args.n_aug,
                                        "offline_augmentation": CONDITIONS[condition]["offline"],
                                        "online_augmentation": CONDITIONS[condition]["online"]})
    print(f"  -> macro-F1 {cases['macro_f1']:.4f}, accuracy "
          f"{cases['correct']}/{cases['total']} = {cases['accuracy']:.4f}")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scales", nargs="+", choices=list(SCALES), default=list(SCALES))
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--tasks", nargs="+", choices=[cv.QUATERNARY, cv.BINARY],
                        default=[cv.QUATERNARY])
    parser.add_argument("--full", action="store_true",
                        help="both tasks: the 3x3 grid twice, for Table 3")
    parser.add_argument("--n-aug", type=int, default=4, help="offline copies per image (4 = 5x)")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=100,
                        help="early stopping, as in stage 2; 0 runs the full budget")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--seed", type=int, default=paths.seed())
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="run only these folds (smoke checks; not reportable)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2 epochs, for wiring checks only")
    args = parser.parse_args()

    if args.full:
        args.tasks = [cv.QUATERNARY, cv.BINARY]
    if args.smoke:
        args.epochs = 2

    folds = cv.make_folds()
    cv.verify_no_test_leakage(folds=folds)
    if args.folds:
        folds = [f for f in folds if f.index in args.folds]

    cells = [(s, c, t) for t in args.tasks for c in args.conditions for s in args.scales]
    print(f"{len(cells)} cell(s) x {len(folds)} fold(s); test partition not read.")
    for s, c, t in cells:
        run_cell(s, c, t, args, folds)

    print("\nThe grid table is built from every finished unit, on any machine, by:")
    print("    python code/protocol/aggregate.py --stage 3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
