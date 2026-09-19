"""Stage 6b — does Equation 2 class weighting help? With vs without, out of fold.

Equation 2, w_i = N / (C * n_i), is the method, applied uniformly to every arm of
every stage. This compares the reported cross-validation (unit `eq2`) against
the identical configuration trained with plain cross-entropy (unit `none`), so
that the weighting is measured rather than assumed to help. There is no other
setting: weighting is on or off.

Read it on what weighting is for — the minority (female) classes and macro-F1 —
not on overall accuracy, which a model can raise by favouring the majority
class. And read the difference against the fold-to-fold noise: two runs whose
difference is smaller than their fold SD are not distinguishable at k = 5.

No training happens here; both units come from `kfold.py`. The test partition is
not read.

    python code/6_kfold_cross_validation/weighting_ablation.py
"""

from __future__ import annotations

import argparse
import sys

from protocol import aggregate, metrics, paths, runner, units

FEMALE_CLASSES = ("Cranio_Feminino", "Pelve_Feminina")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="compare partial units (smoke checks; not reportable)")
    args = parser.parse_args()

    finished = units.load_units(6)
    missing = [u for u in units.WEIGHTING_UNITS if u not in finished]
    if missing:
        raise SystemExit(f"missing stage-6 unit(s) {missing}; run kfold.py --weighting <unit> first.")
    rows = {name: finished[name]["row"] for name in units.WEIGHTING_UNITS}
    partial = [n for n, r in rows.items() if r["folds_run"] != [1, 2, 3, 4, 5]]
    if partial and not args.allow_incomplete:
        raise SystemExit(f"unit(s) {partial} did not run all five folds.")

    print(f"{'':>22} {'Eq. 2':>18} {'none':>18} {'difference':>12}")

    def line(label, eq2, none, fmt="{:.4f}", scale=1.0, unit=""):
        diff = (eq2 - none) * scale
        print(f"{label:>22} {fmt.format(eq2):>18} {fmt.format(none):>18} {diff:>+11.2f}{unit}")
        return diff

    eq2, none = rows["eq2"], rows["none"]
    comparison = {
        "macro_f1_pp": line("OOF case macro-F1", eq2["oof_case_macro_f1"], none["oof_case_macro_f1"],
                            scale=100, unit=" pp"),
        "accuracy_pp": line("OOF case accuracy", eq2["oof_case_accuracy"], none["oof_case_accuracy"],
                            scale=100, unit=" pp"),
        "female_recall_pp": {},
    }
    for cls in FEMALE_CLASSES:
        a, b = eq2["per_class_recall"][cls], none["per_class_recall"][cls]
        diff = (a["recall"] - b["recall"]) * 100
        print(f"{cls + ' recall':>22} {a['correct']:>9}/{a['support']:<8} "
              f"{b['correct']:>9}/{b['support']:<8} {diff:>+11.2f} pp")
        comparison["female_recall_pp"][cls] = diff

    sd_eq2 = eq2["fold_mean_best_epoch"]["sd_ddof1"] * 100
    sd_none = none["fold_mean_best_epoch"]["sd_ddof1"] * 100
    fold_diff = (eq2["fold_mean_best_epoch"]["mean"] - none["fold_mean_best_epoch"]["mean"]) * 100
    print(f"\n  fold-mean Top-1 difference {fold_diff:+.2f} pp; fold SD {sd_eq2:.2f} pp (Eq. 2), "
          f"{sd_none:.2f} pp (none)")
    # Both units predict the same pool subjects on the same folds, so the
    # difference is tested on the pairs rather than read off two intervals.
    eq2_cases, class_names = aggregate.oof_cases(6, "eq2")
    none_cases, _ = aggregate.oof_cases(6, "none")
    paired = metrics.paired_comparison(eq2_cases, none_cases, len(class_names), seed=paths.seed())
    lo, hi = paired["macro_f1_difference_ci95"]
    print(f"  paired, Eq. 2 minus none, on {paired['cases']} cases of {paired['subjects']} subjects:")
    print(f"    macro-F1 difference {paired['macro_f1_difference'] * 100:+.2f} pp, "
          f"95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}] pp, p = {paired['p_bootstrap']:.4f} (bootstrap)")
    print(f"    McNemar: {paired['a_right_b_wrong']} cases right only with Eq. 2, "
          f"{paired['a_wrong_b_right']} right only without, p = {paired['p_mcnemar']:.4f}")

    out = paths.results(units.STAGE_DIRS[6]) / "weighting_ablation.json"
    runner.write_json(out, {
        "units": {"eq2": "eq2/unit.json", "none": "none/unit.json"},
        "comparison": comparison,
        "fold_mean_difference_pp": fold_diff,
        "fold_sd_pp": {"eq2": sd_eq2, "none": sd_none},
        "paired_eq2_minus_none": paired,
        "complete": not partial,
    })
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
