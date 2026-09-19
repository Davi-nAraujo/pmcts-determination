"""Confidence intervals for every reported number.

Words such as "highly reliable" or "robust generalization" have to survive the
interval of the number they describe. This prints those intervals.

Two kinds, and they are not interchangeable:

  * **Wilson**, for a proportion measured once on a fixed set — test-case
    accuracy, or a per-class recall with a single-digit denominator. Preferred
    over the normal approximation, which misbehaves near 0 and 1 and at small n.
  * **Student-t across folds**, for the mean of k fold estimates.

The t-interval understates the true uncertainty, because folds share training
data and are not independent (Bengio & Grandvalet 2004). Say so in the caption;
this script prints the reminder rather than hiding the caveat.

    python code/7_final_training_and_evaluation/stats_report.py
    python code/7_final_training_and_evaluation/stats_report.py --eval <metrics.json> --cv <unit.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from protocol import metrics, paths, runner, units


def report_eval(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {"source": str(path), "split": data.get("split"), "levels": {}}

    for level in ("image_level", "case_level"):
        if level not in data:
            continue
        summary = data[level]
        lo, hi = metrics.wilson_interval(summary["correct"], summary["total"])
        print(f"\n=== {path.parent.name} / {level} ===")
        print(f"  accuracy {summary['correct']}/{summary['total']} = {summary['accuracy']:.4f}  "
              f"Wilson 95% CI [{lo:.4f}, {hi:.4f}]  (width {(hi - lo) * 100:.1f} pp)")
        classes = {}
        for name, stats in summary["per_class"].items():
            clo, chi = metrics.wilson_interval(stats["correct"], stats["support"])
            print(f"    {name:20s} recall {stats['correct']:>3}/{stats['support']:<3} "
                  f"= {stats['recall']:.4f}  [{clo:.3f}, {chi:.3f}]")
            classes[name] = {"correct": stats["correct"], "support": stats["support"],
                             "recall": stats["recall"], "ci95": [clo, chi]}
        out["levels"][level] = {
            "accuracy": summary["accuracy"], "correct": summary["correct"],
            "total": summary["total"], "ci95": [lo, hi], "per_class": classes,
        }

        widest = max(classes.items(), key=lambda kv: kv[1]["ci95"][1] - kv[1]["ci95"][0], default=None)
        if widest:
            name, stats = widest
            width = (stats["ci95"][1] - stats["ci95"][0]) * 100
            if width > 30:
                print(f"\n  NOTE: {name} rests on {stats['support']} cases; its interval is "
                      f"{width:.0f} pp wide.")
                print("        No class-level claim can be made at that denominator.")
    return out


def report_cv(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    data = data.get("detail", data)    # a unit.json holds the summary under "detail"
    print(f"\n=== {path.parent.name} / cross-validation ===")

    out = {"source": str(path)}
    for key, label in (("fold_mean_best_epoch", "best epoch"),
                       ("fold_mean_fixed_endpoint", "fixed endpoint")):
        block = data[key]
        lo, hi = block["ci95"]
        print(f"  {label:16s} {block['mean']:.4f}  SD {block['sd_ddof1']:.4f}  "
              f"95% t-CI [{lo:.4f}, {hi:.4f}]")
        out[key] = block

    optimism = data["best_epoch_optimism_pp"]
    print(f"  optimism         {optimism:+.2f} pp")
    print("    Each fold is scored at the epoch that scored highest on that same")
    print("    fold, so the best-epoch figure is a maximum over epochs on the")
    print("    evaluation data. Report both numbers.")

    cases = data["out_of_fold_case_level"]
    lo, hi = cases["accuracy_ci95"]
    print(f"\n  out-of-fold cases {cases['correct']}/{cases['total']} = {cases['accuracy']:.4f}  "
          f"Wilson 95% CI [{lo:.4f}, {hi:.4f}]")
    out["out_of_fold_case_level"] = {
        "accuracy": cases["accuracy"], "correct": cases["correct"],
        "total": cases["total"], "ci95": cases["accuracy_ci95"],
    }

    folds = [f["best_top1"] for f in data["folds"]]
    print(f"  fold range        {min(folds):.4f} - {max(folds):.4f} "
          f"({(max(folds) - min(folds)) * 100:.2f} pp)")
    print("\n  Folds share training data and are not independent, so the t-interval")
    print("  understates the uncertainty (Bengio & Grandvalet 2004). State this.")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", type=Path, nargs="*", default=None,
                        help="metrics.json from eval.py (default: the delivered seed)")
    parser.add_argument("--cv", type=Path, nargs="*", default=None,
                        help="unit.json from kfold.py (default: the reported cross-validation)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    stage7 = paths.results(units.STAGE_DIRS[7])
    if args.eval is None:
        args.eval = [p for p in [stage7 / units.seed_unit(units.DELIVERED_SEED) / "test_eval" / "metrics.json"]
                     if p.exists()]
    if args.cv is None:
        args.cv = [p for p in [paths.results(units.STAGE_DIRS[6]) / units.REPORTED_CV_UNIT / "unit.json"]
                   if p.exists()]
    if not args.eval and not args.cv:
        parser.error("no stage-6 or stage-7 results found; pass --eval and/or --cv")

    payload = {"eval": [report_eval(p) for p in args.eval],
               "cv": [report_cv(p) for p in args.cv]}

    out = args.out or stage7 / "stats_report.json"
    runner.write_json(out, payload)
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
