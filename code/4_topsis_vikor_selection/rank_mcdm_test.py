"""Stage 4 — TOPSIS and VIKOR on the stage-3 configurations scored on the TEST partition.

The decision matrix here is image-level on the 23 held-out test subjects
(506 images: 154 female, 352 male), one row per stage-3 cell. The methods are
the ones in rank_mcdm.py, imported rather than copied: equal-weight TOPSIS and
Shannon-entropy VIKOR with v = 0.5. TOPSIS decides; VIKOR confirms.

Input: results/4_topsis_vikor_selection/test_metrics_<task>.json, the compiled
per-cell test metrics (resultados_2609, 2026-09-26). In the files as received,
the precision and recall columns were swapped — the "precision" columns had the
class supports (77/77/176/176, or 154/352) as denominators. The committed inputs
are corrected; `correct_swapped_columns` below is the correction, kept so it can
be re-applied to the originals. Neither method's ranking depends on it (both are
invariant to a permutation of criteria), but the per-class numbers do.

Class indices follow the input files. In the quaternary files class_0 and class_1
are the two female classes (support 77 each) and class_2 and class_3 the two male
classes (176 each).

    python code/4_topsis_vikor_selection/rank_mcdm_test.py --task quaternary
    python code/4_topsis_vikor_selection/rank_mcdm_test.py --task binary
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from protocol import paths, runner, units

_spec = importlib.util.spec_from_file_location("rank_mcdm", Path(__file__).with_name("rank_mcdm.py"))
rank_mcdm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rank_mcdm)

N_CLASSES = {"quaternary": 4, "binary": 2}
TEST_IMAGES = 506


def correct_swapped_columns(row: dict, n_classes: int) -> dict:
    """Swap precision and recall back, per class and macro."""
    fixed = dict(row)
    for k in range(n_classes):
        fixed[f"class_{k}_precision"] = row[f"class_{k}_recall"]
        fixed[f"class_{k}_recall"] = row[f"class_{k}_precision"]
    fixed["macro_precision"], fixed["macro_recall"] = row["macro_recall"], row["macro_precision"]
    return fixed


def criteria_for(n_classes: int) -> list[str]:
    criteria = [f"class_{k}_{m}" for k in range(n_classes) for m in ("precision", "recall", "f1")]
    return criteria + ["macro_precision", "macro_recall", "macro_f1", "accuracy"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="quaternary", choices=list(N_CLASSES))
    parser.add_argument("--topsis-weights", default="equal", choices=["equal", "entropy"])
    args = parser.parse_args()

    stage_dir = paths.results(units.STAGE_DIRS[4])
    source = stage_dir / f"test_metrics_{args.task}.json"
    rows = sorted(json.loads(source.read_text(encoding="utf-8")), key=lambda r: r["model_cell"])
    missing = sorted({c for c in units.GRID_CELLS if c.endswith(f"_{args.task}")} - {r["model_cell"] for r in rows})
    if missing:
        raise SystemExit(f"test metrics missing for {missing}")

    criteria = criteria_for(N_CLASSES[args.task])
    matrix = np.array([[r[c] for c in criteria] for r in rows], dtype=float)
    labels = [f"{r['scale']} - {r['condition']}" for r in rows]
    print(f"decision matrix: {matrix.shape[0]} configurations x {matrix.shape[1]} criteria "
          f"(test partition, image level, {TEST_IMAGES} images)")
    print(f"tie-break rule: {rank_mcdm.PRIMARY.upper()} decides, VIKOR confirms.\n")

    w_entropy = rank_mcdm.entropy_weights(matrix)
    w_topsis = (np.full(matrix.shape[1], 1 / matrix.shape[1])
                if args.topsis_weights == "equal" else w_entropy)
    t = rank_mcdm.topsis(matrix, w_topsis)
    v = rank_mcdm.vikor(matrix, w_entropy)
    order_topsis = np.argsort(-t["C"], kind="stable")
    order_vikor = np.argsort(v["Q"], kind="stable")

    print("TOPSIS")
    print(f"{'rank':>5} {'configuration':>20} {'S+':>9} {'S-':>9} {'C':>9}")
    for rank, i in enumerate(order_topsis, start=1):
        print(f"{rank:>5} {labels[i]:>20} {t['S_plus'][i]:>9.4f} {t['S_minus'][i]:>9.4f} {t['C'][i]:>9.4f}")
    print("\nVIKOR (Shannon-entropy weights)")
    print(f"{'rank':>5} {'configuration':>20} {'S':>9} {'R':>9} {'Q':>9}")
    for rank, i in enumerate(order_vikor, start=1):
        print(f"{rank:>5} {labels[i]:>20} {v['S'][i]:>9.4f} {v['R'][i]:>9.4f} {v['Q'][i]:>9.4f}")

    winner_t, winner_v = labels[order_topsis[0]], labels[order_vikor[0]]
    agree = winner_t == winner_v
    print(f"\nSELECTED: {winner_t} — " + ("both methods agree." if agree
          else f"by the pre-declared rule; VIKOR preferred {winner_v}."))

    out = stage_dir / f"mcdm_test_{args.task}.json"
    runner.write_json(out, {
        "task": args.task,
        "source": paths.portable(str(source)),
        "measured_on": "test partition, image level",
        "primary_method": rank_mcdm.PRIMARY,
        "topsis_weighting": args.topsis_weights,
        "vikor_v": rank_mcdm.VIKOR_V,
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
    })
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
