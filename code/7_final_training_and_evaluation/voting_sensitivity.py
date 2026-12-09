"""How much does Equation 1 actually buy, and at what K?

For K = 1..11 projections per case, a random subset of K is averaged and the
case predicted, over many trials. Measured **out of fold**, on the ~230 pool
cases of the reported cross-validation, from stored predictions — not on the
46-case test split, for two reasons:

  * it would be a further read of the test partition, which is otherwise read only for the stage-3/4 ranking and the stage-7 evaluation;
  * every one of those 46 cases has exactly 11 projections, so at K = 11 the "random
    subset" is the whole set, nothing is sampled, and the standard deviation is
    structurally zero rather than small — not comparable to the rows above it.

The output flags whether the curve is monotone in K and where it saturates, so
the paper describes the curve that was measured rather than an assumed one.

Runs on a saved `oof_predictions.npz`, so it costs no GPU time.

    python code/7_final_training_and_evaluation/voting_sensitivity.py
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from protocol import cv_run, paths, runner, units


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", type=Path, default=None,
                        help="default: the reported cross-validation (stage 6, unit eq2)")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 7, 9, 11])
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    args.oof = args.oof or (paths.results(units.STAGE_DIRS[6]) / units.REPORTED_CV_UNIT
                            / "oof_predictions.npz")
    records, class_names = cv_run.load_oof(args.oof)
    rng = np.random.default_rng(args.seed)

    # Group the per-image probability vectors by case.
    cases: dict[tuple[int, str], list] = defaultdict(list)
    for true_idx, subject, probs in records:
        cases[(true_idx, subject)].append(np.asarray(probs))

    sizes = [len(v) for v in cases.values()]
    print(f"{len(cases)} cases, {sum(sizes)} projections")
    print(f"projections per case: min {min(sizes)}, median {int(np.median(sizes))}, max {max(sizes)}")

    rows = []
    for k in args.ks:
        eligible = {key: v for key, v in cases.items() if len(v) >= k}
        if not eligible:
            print(f"  K={k}: no case has {k} projections; skipped")
            continue

        # A case whose projection count equals K contributes the same answer in
        # every trial. Counting them makes a structurally-zero SD visible.
        exact = sum(1 for v in eligible.values() if len(v) == k)

        accuracies = []
        for _ in range(args.trials):
            correct = 0
            for (true_idx, _subject), vectors in eligible.items():
                idx = rng.choice(len(vectors), size=k, replace=False)
                mean = np.mean([vectors[i] for i in idx], axis=0)
                correct += int(np.argmax(mean) == true_idx)
            accuracies.append(correct / len(eligible))

        mean_acc = float(np.mean(accuracies))
        sd = float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0
        rows.append({
            "K": k, "mean_accuracy": mean_acc, "sd": sd,
            "cases_used": len(eligible), "cases_with_exactly_K": exact,
            "sampling_degenerate": exact == len(eligible),
        })

    print(f"\n{'K':>4} {'accuracy':>10} {'SD':>9} {'cases':>8} {'exactly K':>11}")
    for row in rows:
        note = "  <- nothing sampled" if row["sampling_degenerate"] else ""
        print(f"{row['K']:>4} {row['mean_accuracy']:>10.4f} {row['sd']:>9.4f} "
              f"{row['cases_used']:>8} {row['cases_with_exactly_K']:>11}{note}")

    if rows:
        first, best = rows[0], max(rows, key=lambda r: r["mean_accuracy"])
        gain = (best["mean_accuracy"] - first["mean_accuracy"]) * 100
        print(f"\n  K=1 -> best (K={best['K']}): {gain:+.2f} pp")
        monotone = all(b["mean_accuracy"] >= a["mean_accuracy"] - 1e-9
                       for a, b in zip(rows, rows[1:]))
        print(f"  monotone in K: {monotone}")
        if not monotone:
            print("    The curve is not monotone. Do not describe it as one;")
            print("    report the maximum and where it saturates.")
        # Where does the curve stop moving?
        for a, b in zip(rows, rows[1:]):
            if b["mean_accuracy"] - a["mean_accuracy"] < 0.002:
                print(f"  saturates by K={a['K']} (gain below 0.2 pp thereafter)")
                break

    out = args.out or paths.results(units.STAGE_DIRS[7]) / "voting_sensitivity.json"
    runner.write_json(out, {
        "source": str(args.oof), "trials": args.trials, "seed": args.seed,
        "measured_on": "out-of-fold pool cases", "rows": rows,
    })
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
