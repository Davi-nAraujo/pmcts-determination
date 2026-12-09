"""Stage 6 — the reported cross-validation (Table 10), with and without Equation 2.

Runs the configuration fixed by stages 2-5 — YOLO26n from its ImageNet
classification checkpoint, at 448 px, with stage 5's hyperparameters — across the
five folds of the 117-subject pool, and reports:

  * per-fold Top-1 at the peak epoch AND at the fixed endpoint;
  * the gap between them, which is the optimism of best-epoch scoring;
  * pooled out-of-fold case-level metrics over every pool subject.

Two units, independent of each other:

    eq2    Equation 2 class weighting — the method, and Table 10
    none   plain cross-entropy — the ablation that tests whether weighting helps

`weighting_ablation.py` compares them once both exist. This stage does NOT
choose anything; the test partition is not read.

    python code/6_kfold_cross_validation/kfold.py --weighting eq2
    python code/6_kfold_cross_validation/kfold.py --weighting none
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from protocol import cv_harness as cv
from protocol import cv_run, paths, runner, units

STAGE = 6


def tuned_hyp_path() -> Path:
    return paths.results(units.STAGE_DIRS[5]) / units.TUNING_UNIT / "TUNED_HP.yaml"


def report(summary: dict) -> None:
    print(f"\n=== {summary['run_name']} ({summary['task']}) ===")
    print(f"{'fold':>6} {'best':>8} {'last':>8} {'epoch':>8} {'lr0':>10}")
    for fold in summary["folds"]:
        lr = fold["effective_lr0"]
        lr_text = f"{lr:.5f}" if lr == lr else "n/a"   # NaN check without importing math
        print(f"{fold['fold']:>6} {fold['best_top1']:>8.4f} {fold['last_top1']:>8.4f} "
              f"{fold['best_epoch']:>4}/{fold['total_epochs']:<3} {lr_text:>10}")

    best = summary["fold_mean_best_epoch"]
    last = summary["fold_mean_fixed_endpoint"]
    print(f"\n  best epoch      {best['mean']:.4f}  SD {best['sd_ddof1']:.4f}  "
          f"95% CI [{best['ci95'][0]:.4f}, {best['ci95'][1]:.4f}]")
    print(f"  fixed endpoint  {last['mean']:.4f}  SD {last['sd_ddof1']:.4f}  "
          f"95% CI [{last['ci95'][0]:.4f}, {last['ci95'][1]:.4f}]")
    print(f"  optimism        {summary['best_epoch_optimism_pp']:+.2f} pp")

    cases = summary["out_of_fold_case_level"]
    print(f"\n  out-of-fold cases  {cases['correct']}/{cases['total']} = {cases['accuracy']:.4f}  "
          f"95% CI [{cases['accuracy_ci95'][0]:.4f}, {cases['accuracy_ci95'][1]:.4f}]")
    print(f"  macro F1           {cases['macro_f1']:.4f}  "
          f"95% CI [{cases['macro_f1_ci95'][0]:.4f}, {cases['macro_f1_ci95'][1]:.4f}]")
    for name, stats in cases["per_class"].items():
        lo, hi = stats["recall_ci95"]
        print(f"    {name:20s} recall {stats['correct']:>3}/{stats['support']:<3} "
              f"= {stats['recall']:.4f}  [{lo:.3f}, {hi:.3f}]")

    if cases["misclassified"]:
        print(f"\n  misclassified cases ({len(cases['misclassified'])}):")
        for m in cases["misclassified"]:
            print(f"    {m['subject']:12s} {m['true']} -> {m['predicted']}")

    nan_folds = [f["fold"] for f in summary["folds"] if f["nan_val_loss_epochs"]]
    if nan_folds:
        print(f"\n  WARNING: NaN validation loss in fold(s) {nan_folds} — "
              f"the learning rate is probably too high.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weighting", default=units.REPORTED_CV_UNIT, choices=list(units.WEIGHTING_UNITS))
    parser.add_argument("--hyp", type=Path, default=None,
                        help="hyperparameter YAML (default: stage 5's TUNED_HP.yaml)")
    parser.add_argument("--baseline-hyp", action="store_true",
                        help="use protocol/baseline_hyp.yaml instead (smoke checks only)")
    parser.add_argument("--task", default=cv.QUATERNARY, choices=[cv.QUATERNARY, cv.BINARY])
    parser.add_argument("--model", default="yolo26n-cls.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--seed", type=int, default=paths.seed())
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="run only these folds (smoke checks; not reportable)")
    parser.add_argument("--keep-weights", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2 epochs, baseline hyp")
    args = parser.parse_args()

    if args.smoke:
        args.epochs, args.baseline_hyp = 2, True
    if args.baseline_hyp:
        hyp_path = None
    else:
        hyp_path = args.hyp or tuned_hyp_path()
        if not hyp_path.exists():
            raise SystemExit(f"{hyp_path} not found. Stage 5 runs before stage 6; "
                             f"pass --hyp, or --baseline-hyp for a smoke check.")

    folds = cv.make_folds()
    cv.verify_no_test_leakage(folds=folds)
    if args.folds:
        folds = [f for f in folds if f.index in args.folds]

    unit = units.begin_unit(STAGE, args.weighting)
    config = runner.TrainConfig(
        model=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        weighted=units.WEIGHTING_UNITS[args.weighting],
        seed=args.seed,
        hyp=runner.load_hyp(hyp_path),
    )
    result = cv_run.run_cv(config, unit, task=args.task, folds=folds,
                           keep_weights=args.keep_weights, resume=not args.no_resume)
    summary = result.summary()
    cases = summary["out_of_fold_case_level"]

    row = {
        "weighting": args.weighting,
        "equation_2": config.weighted,
        "folds_run": [f.index for f in folds],
        "hyperparameters": "baseline" if hyp_path is None else paths.portable(str(hyp_path)),
        "fold_mean_best_epoch": summary["fold_mean_best_epoch"],
        "fold_mean_fixed_endpoint": summary["fold_mean_fixed_endpoint"],
        "best_epoch_optimism_pp": summary["best_epoch_optimism_pp"],
        "oof_case_macro_f1": cases["macro_f1"],
        "oof_case_macro_f1_ci95": cases["macro_f1_ci95"],
        "oof_case_accuracy": cases["accuracy"],
        "oof_case_accuracy_ci95": cases["accuracy_ci95"],
        "oof_correct": cases["correct"],
        "oof_total": cases["total"],
        "per_class_recall": {k: {"correct": v["correct"], "support": v["support"],
                                 "recall": v["recall"], "ci95": v["recall_ci95"]}
                             for k, v in cases["per_class"].items()},
    }
    units.write_unit(STAGE, args.weighting, row, summary)
    report(summary)
    print(f"\nwritten: {unit / 'unit.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
