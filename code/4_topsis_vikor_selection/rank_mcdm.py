"""Stage 4 — multi-criteria selection by TOPSIS and VIKOR (Tables 7 and 8).

NOTE: this is the cross-validated variant of the original plan; it ranks
cross-validated stage-3 units by their out-of-fold metrics. Those units are not
part of this release (repository history, commit aadfa86).
The article ranks the stage-3 cells on the test partition instead, with
rank_mcdm_test.py, which imports the TOPSIS and VIKOR functions defined here.

An implementation of the manuscript's own equations, run on the out-of-fold
case-level metrics of the stage-3 units, so the decision matrix is measured on
the same cross-validation as everything else and never on the test partition.

The decision matrix is 16 criteria, as Section IV-B describes: precision, recall
and F1 for each of the four classes (12), plus macro precision, recall and F1
(3), plus overall accuracy (1). All are benefit criteria — larger is better.

TOPSIS (Section III-H):
    r_ij = x_ij / sqrt(sum_i x_ij^2)                       vector normalisation (Eq. 3)
    v_ij = w_j * r_ij                                      weighting (Eq. 4)
    A+ = max_i v_ij ,  A- = min_i v_ij                     ideal and anti-ideal
    S_i± = sqrt(sum_j (v_ij - A_j±)^2)                     separation
    C_i  = S_i- / (S_i+ + S_i-)                            proximity; higher is better

VIKOR, with Shannon-entropy weights:
    p_ij = x_ij / sum_i x_ij ;  e_j = -(1/ln m) sum_i p_ij ln p_ij
    w_j  = (1 - e_j) / sum_j (1 - e_j)                     objective weights
    S_i  = sum_j w_j (f_j* - x_ij)/(f_j* - f_j^-)          group utility
    R_i  = max_j w_j (f_j* - x_ij)/(f_j* - f_j^-)          individual regret
    Q_i  = v (S_i - S*)/(S^- - S*) + (1-v)(R_i - R*)/(R^- - R*)   ; lower is better

**The tie-break rule is fixed here, before any result is seen:** TOPSIS decides,
VIKOR confirms. If they disagree, that disagreement is reported rather than
resolved by picking the more convenient one.

    python code/4_topsis_vikor_selection/rank_mcdm.py --task quaternary
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from protocol import dataset as ds
from protocol import paths, runner, units

# TOPSIS decides; VIKOR confirms. Stated before the numbers are read.
PRIMARY = "topsis"
VIKOR_V = 0.5   # equal weight to group utility and individual regret


def build_decision_matrix(rows: list[dict], task: str) -> tuple[np.ndarray, list[str], list[str]]:
    """The 16-criterion matrix: per-class P/R/F1, macro P/R/F1, accuracy."""
    class_names = ds.BINARY_CLASS_NAMES if task == "binary" else ds.CLASS_NAMES
    criteria: list[str] = []
    for name in class_names:
        criteria += [f"{name}_precision", f"{name}_recall", f"{name}_f1"]
    criteria += ["macro_precision", "macro_recall", "macro_f1", "accuracy"]

    matrix, labels = [], []
    for row in rows:
        values = []
        for name in class_names:
            stats = row["per_class"][name]
            values += [stats["precision"], stats["recall"], stats["f1"]]
        values += [row["macro_precision"], row["macro_recall"],
                   row["oof_case_macro_f1"], row["oof_case_accuracy"]]
        matrix.append(values)
        labels.append(f"{row['scale']} - {row['condition']}")

    return np.asarray(matrix, dtype=float), labels, criteria


def entropy_weights(matrix: np.ndarray) -> np.ndarray:
    """Shannon-entropy objective weights.

    A criterion on which the alternatives barely differ carries little
    information and receives little weight. With metrics as correlated as these,
    expect the weight to concentrate on the minority-class columns — which is
    the intended behaviour, not a bug.
    """
    m = matrix.shape[0]
    column_sums = matrix.sum(axis=0)
    # A criterion that is identically zero carries no information.
    safe = np.where(column_sums > 0, column_sums, 1.0)
    p = matrix / safe
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 0, np.log(p), 0.0)
    e = -(p * log_p).sum(axis=0) / np.log(m)
    d = 1.0 - e
    total = d.sum()
    return d / total if total > 0 else np.full(matrix.shape[1], 1 / matrix.shape[1])


def topsis(matrix: np.ndarray, weights: np.ndarray) -> dict:
    norms = np.sqrt((matrix ** 2).sum(axis=0))
    norms = np.where(norms > 0, norms, 1.0)
    r = matrix / norms
    v = r * weights

    ideal_best = v.max(axis=0)      # every criterion is a benefit criterion
    ideal_worst = v.min(axis=0)

    s_plus = np.sqrt(((v - ideal_best) ** 2).sum(axis=1))
    s_minus = np.sqrt(((v - ideal_worst) ** 2).sum(axis=1))
    denom = s_plus + s_minus
    closeness = np.where(denom > 0, s_minus / np.where(denom > 0, denom, 1.0), 0.0)
    return {"S_plus": s_plus, "S_minus": s_minus, "C": closeness}


def vikor(matrix: np.ndarray, weights: np.ndarray, v: float = VIKOR_V) -> dict:
    best = matrix.max(axis=0)
    worst = matrix.min(axis=0)
    spread = np.where(best - worst > 0, best - worst, 1.0)

    normalized = weights * (best - matrix) / spread
    S = normalized.sum(axis=1)
    R = normalized.max(axis=1)

    def scale(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

    Q = v * scale(S) + (1 - v) * scale(R)
    return {"S": S, "R": R, "Q": Q}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="quaternary", choices=["quaternary", "binary"])
    parser.add_argument("--topsis-weights", default="equal", choices=["equal", "entropy"],
                        help="the manuscript weights TOPSIS but does not say how; equal is the default")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="rank whatever cells exist (smoke checks; not reportable)")
    args = parser.parse_args()

    finished = units.load_units(3)
    rows = [u["row"] for u in finished.values() if u["row"]["task"] == args.task]
    expected = [c for c in units.GRID_CELLS if c.endswith(f"_{args.task}")]
    missing = sorted(set(expected) - {r["cell"] for r in rows})
    partial = sorted(r["cell"] for r in rows if r.get("folds_run") != [1, 2, 3, 4, 5])
    if (missing or partial) and not args.allow_incomplete:
        raise SystemExit(f"stage 3 is not complete for {args.task}: missing {missing}, "
                         f"partial {partial}. Run the remaining cells first.")
    if len(rows) < 2:
        raise SystemExit(f"need at least two configurations for {args.task}, found {len(rows)}")
    rows.sort(key=lambda r: r["cell"])

    matrix, labels, criteria = build_decision_matrix(rows, args.task)
    print(f"decision matrix: {matrix.shape[0]} configurations x {matrix.shape[1]} criteria")
    print(f"tie-break rule fixed in advance: {PRIMARY.upper()} decides, VIKOR confirms.\n")

    w_entropy = entropy_weights(matrix)
    w_topsis = (np.full(matrix.shape[1], 1 / matrix.shape[1])
                if args.topsis_weights == "equal" else w_entropy)

    t = topsis(matrix, w_topsis)
    v = vikor(matrix, w_entropy)

    order_topsis = np.argsort(-t["C"])       # higher C is better
    order_vikor = np.argsort(v["Q"])         # lower Q is better

    print("TABLE 4 — TOPSIS")
    print(f"{'rank':>5} {'configuration':>24} {'S+':>9} {'S-':>9} {'C':>9}")
    for rank, i in enumerate(order_topsis, start=1):
        print(f"{rank:>5} {labels[i]:>24} {t['S_plus'][i]:>9.4f} {t['S_minus'][i]:>9.4f} {t['C'][i]:>9.4f}")

    print("\nTABLE 5 — VIKOR (Shannon-entropy weights)")
    print(f"{'rank':>5} {'configuration':>24} {'S':>9} {'R':>9} {'Q':>9}")
    for rank, i in enumerate(order_vikor, start=1):
        print(f"{rank:>5} {labels[i]:>24} {v['S'][i]:>9.4f} {v['R'][i]:>9.4f} {v['Q'][i]:>9.4f}")

    winner_t, winner_v = labels[order_topsis[0]], labels[order_vikor[0]]
    print(f"\nTOPSIS: {winner_t}")
    print(f"VIKOR : {winner_v}")
    agree = winner_t == winner_v
    if agree:
        print(f"\nSELECTED: {winner_t} — both methods agree.")
    else:
        print(f"\nSELECTED: {winner_t} — by the pre-declared rule ({PRIMARY.upper()} decides).")
        print(f"  VIKOR preferred {winner_v}. Report the disagreement; do not suppress it.")

    # The accuracy spread across the whole grid bounds how much this choice can
    # matter. If it is small relative to the confidence intervals, the ranking is
    # a screening step and the paper should say so.
    accuracies = [r["oof_case_accuracy"] for r in rows]
    spread_pp = (max(accuracies) - min(accuracies)) * 100
    best_row = next(r for r in rows if f"{r['scale']} - {r['condition']}" == winner_t)
    lo, hi = best_row["oof_case_accuracy_ci95"]
    print(f"\n  grid spread      {spread_pp:.2f} pp across {len(rows)} configurations")
    print(f"  winner CI width  {(hi - lo) * 100:.2f} pp")
    if spread_pp < (hi - lo) * 100:
        print("  => the grid spread is inside the winner's own interval; describe this as")
        print("     a screening step, not a statistically separated ranking.")

    top_criteria = np.argsort(-w_entropy)[:5]
    print("\n  highest entropy weights (where the configurations actually differ):")
    for j in top_criteria:
        print(f"    {criteria[j]:32s} {w_entropy[j]:.4f}")

    out = paths.results(units.STAGE_DIRS[4]) / f"mcdm_{args.task}.json"
    runner.write_json(out, {
        "task": args.task,
        "primary_method": PRIMARY,
        "topsis_weighting": args.topsis_weights,
        "vikor_v": VIKOR_V,
        "criteria": criteria,
        "configurations": labels,
        "decision_matrix": matrix.tolist(),
        "entropy_weights": w_entropy.tolist(),
        "topsis": {"S_plus": t["S_plus"].tolist(), "S_minus": t["S_minus"].tolist(),
                   "C": t["C"].tolist(), "ranking": [labels[i] for i in order_topsis]},
        "vikor": {"S": v["S"].tolist(), "R": v["R"].tolist(), "Q": v["Q"].tolist(),
                  "ranking": [labels[i] for i in order_vikor]},
        "selected": winner_t,
        "methods_agree": bool(agree),
        "grid_spread_pp": spread_pp,
        "complete": not missing and not partial,
    })
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
