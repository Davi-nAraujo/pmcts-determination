"""Stage 7a — train the final model on the full 117-subject pool, under one seed.

No selection happens here. The budget is fixed in advance, early stopping is
disabled, and the weights taken are `last.pt`, not `best.pt`.

The final model is trained five times, under the seeds declared in
`protocol/units.py` before any of them ran. Seed 42 is the delivered model; the
other four give the seed-to-seed distribution that is reported beside it. Each
seed is one unit of work, written to results/7_final_training_and_evaluation/seed_<S>/.

Ultralytics requires a `val/` directory to exist, so this builds one pointing at
the same images as `train/`. **Nothing reads its metric.** `patience=0` disables
early stopping (`EarlyStopping` treats 0 as infinity), and `last.pt` is taken
regardless, so no decision anywhere depends on a score computed over training
images — which would otherwise saturate within a few epochs and stop the run for
a reason unrelated to convergence. The reported number comes from stage 7b, on
the test partition.

    python code/7_final_training_and_evaluation/final_train.py --seed 42
    python code/7_final_training_and_evaluation/eval.py --seed 42
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from protocol import cv_harness as cv
from protocol import dataset as ds
from protocol import paths, runner, units

STAGE = 7


def build_pool_tree(dest: Path, task: str = cv.QUATERNARY, link: bool = True) -> dict:
    """Materialise the whole train+val pool as a YOLO tree.

    `val/` mirrors `train/` because the framework demands the directory. Its
    metric is a training metric and is used by nothing.
    """
    if dest.exists():
        shutil.rmtree(dest)

    subjects, sexes = ds.collect_subjects(paths.data(), splits=("train", "val"))
    class_names = ds.BINARY_CLASS_NAMES if task == cv.BINARY else ds.CLASS_NAMES

    counts = {name: 0 for name in class_names}
    for split in ("train", "val"):
        for name in class_names:
            (dest / split / name).mkdir(parents=True, exist_ok=True)

    for subject_dir, sex in zip(subjects, sexes):
        for region, suffix, image in ds.iter_images(subject_dir):
            cls = sex if task == cv.BINARY else ds.CLASS_MAP.get((sex, region))
            if cls is None:
                continue
            prefix = suffix if task == cv.QUATERNARY else f"{suffix}-{region}"
            filename = ds.flat_filename(subject_dir.name, prefix, image.name)
            for split in ("train", "val"):
                target = dest / split / cls / filename
                if link:
                    target.symlink_to(image.resolve())
                else:
                    shutil.copy(image, target)
            counts[cls] += 1

    return {"subjects": len(subjects), "per_class": counts, "images": sum(counts.values())}


def tuned_hyp_path() -> Path:
    return paths.results(units.STAGE_DIRS[5]) / units.TUNING_UNIT / "TUNED_HP.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=units.DELIVERED_SEED,
                        help=f"one of the declared seeds {list(units.FINAL_SEEDS)}")
    parser.add_argument("--hyp", type=Path, default=None,
                        help="hyperparameter YAML (default: stage 5's TUNED_HP.yaml)")
    parser.add_argument("--baseline-hyp", action="store_true",
                        help="use protocol/baseline_hyp.yaml instead (smoke checks only)")
    parser.add_argument("--task", default=cv.QUATERNARY, choices=[cv.QUATERNARY, cv.BINARY])
    parser.add_argument("--model", default="yolo26n-cls.pt")
    parser.add_argument("--epochs", type=int, default=100,
                        help="fixed in advance; must equal the stage-6 fold budget")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--smoke", action="store_true", help="2 epochs, baseline hyp")
    args = parser.parse_args()

    if args.seed not in units.FINAL_SEEDS:
        raise SystemExit(f"seed {args.seed} is not one of the declared seeds {list(units.FINAL_SEEDS)}")
    if args.smoke:
        args.epochs, args.baseline_hyp = 2, True
    if args.baseline_hyp:
        hyp_path = None
    else:
        hyp_path = args.hyp or tuned_hyp_path()
        if not hyp_path.exists():
            raise SystemExit(f"{hyp_path} not found. Stage 5 runs before stage 7; "
                             f"pass --hyp, or --baseline-hyp for a smoke check.")

    name = units.seed_unit(args.seed)
    unit = units.begin_unit(STAGE, name)
    work = paths.work(f"final_pool/{name}")

    census = build_pool_tree(work, task=args.task)
    print(f"pool: {census['subjects']} subjects, {census['images']} images")
    for cls, n in census["per_class"].items():
        print(f"  {cls:20s} {n}")

    config = runner.TrainConfig(
        model=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=0,          # early stopping disabled; the budget is the budget
        seed=args.seed,
        hyp=runner.load_hyp(hyp_path),
    )

    print(f"\ntraining {args.epochs} epochs on the full pool, seed {args.seed} "
          f"(no early stopping, last.pt kept)")
    log_path = unit / "final_model.log"
    weights_dir = runner.train_fold(config, work, project=unit, name="final_model", log_path=log_path)
    runner.make_portable(unit / "final_model" / "args.yaml")

    # last.pt, never best.pt: `best` would be chosen on a metric computed over
    # the training images themselves.
    delivered = unit / "final_model" / "final.pt"
    shutil.copy(weights_dir / "last.pt", delivered)

    trace = runner.epoch_summary(unit / "final_model" / "results.csv")
    runner.write_json(unit / "final_train.json", {
        "seed": args.seed,
        "delivered": args.seed == units.DELIVERED_SEED,
        "task": args.task,
        "config": config.summary(),
        "hyperparameters": "baseline" if hyp_path is None else paths.portable(str(hyp_path)),
        "pool": census,
        "epochs_declared": args.epochs,
        "epochs_run": trace.get("total_epochs"),
        "weights_taken": "last.pt",
        "optimizer_built": runner.parse_optimizer(log_path.read_text(encoding="utf-8", errors="replace")),
        "effective_lr0": trace.get("effective_lr0"),
        "note": "val/ mirrors train/ because Ultralytics requires it; its metric is unused.",
    })

    print(f"\nepochs declared {args.epochs}, epochs run {trace.get('total_epochs')}")
    if trace.get("total_epochs") != args.epochs:
        print("  WARNING: the run did not use its full budget — check that patience is 0.")
    print(f"final model: {paths.portable(str(delivered))}")
    print(f"next: python code/7_final_training_and_evaluation/eval.py --seed {args.seed}")

    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
