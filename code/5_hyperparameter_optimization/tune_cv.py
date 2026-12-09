"""Stage 5 — genetic hyperparameter search, scored by cross-validation (Table 9).

A genetic algorithm with Ultralytics' own evolution operators, re-implemented
in-process so that each candidate is scored the way everything else in this
study is scored: 5-fold subject-level cross-validation over the 117-subject pool,
with the Equation 2 loss attached.

**Why not `model.tune()`.** Ultralytics' tuner cannot do that, for two reasons
verified in the 8.4.32 source:

  1. It scores each candidate on a *single* train/val split. The validation
     partition is 13 subjects — too few to rank candidates on, by the same
     argument that has stages 2-4 cross-validated.
  2. `engine/tuner.py` trains every iteration in a **CLI subprocess**. The
     weighted loss is injected by an in-process `on_train_start` callback, which
     a subprocess never sees, so the native tuner would optimise hyperparameters
     for an *unweighted* model and then apply them to a weighted one.

**The operators are Ultralytics' (`Tuner._crossover`, `Tuner._mutate`):**

  * parents: the 9 best candidates so far;
  * BLX-alpha crossover (alpha = 0.2) over 9 parents drawn with probability
    proportional to (fitness - min fitness + 1e-6);
  * multiplicative mutation: each gene, with probability 0.5, is multiplied by
    exp(N(0, (0.2 * gain)^2)) clipped to [0.25, 4], redrawn until at least one
    gene changes;
  * clipped to the search bounds and rounded to 5 decimals.

Two differences, both deliberate: the generator is seeded (Ultralytics reseeds
from the clock on every iteration, so no two searches are alike), and the
fitness is the pooled out-of-fold case-level macro-F1 rather than
(top1 + top5) / 2, which is compressed into [0.5, 1.0] at four classes because
top5 is identically 1.

The search space holds only parameters a classification run actually applies.
The first candidate is the documented baseline (protocol/baseline_hyp.yaml).

The search is one unit of work (protocol/units.py) and runs sequentially on one
machine: results/5_hyperparameter_optimization/ga_search/.

    python code/5_hyperparameter_optimization/tune_cv.py
    python code/5_hyperparameter_optimization/tune_cv.py --resume
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import numpy as np
import yaml

from protocol import cv_harness as cv
from protocol import cv_run, paths, runner, units

STAGE = 5

# (low, high[, gain]). Every entry is read by ClassificationDataset or the
# optimizer; gains follow Ultralytics' default space.
SEARCH_SPACE = {
    # Capped at 3e-3 rather than Ultralytics' 1e-2: AdamW rates approaching 1e-2
    # drive the validation loss of this model to NaN on this corpus.
    "lr0": (1e-5, 3e-3),
    "lrf": (0.01, 1.0),
    "momentum": (0.7, 0.98, 0.3),
    "weight_decay": (0.0, 0.001),
    "warmup_epochs": (0.0, 5.0),
    "warmup_momentum": (0.0, 0.95),
    "scale": (0.0, 0.95),
    "fliplr": (0.0, 1.0),
    "erasing": (0.0, 0.8),
    "hsv_h": (0.0, 0.1),
    "hsv_s": (0.0, 0.9),
    "hsv_v": (0.0, 0.9),
}

# Held fixed rather than searched, each for a stated reason.
FIXED = {
    # Vertical flipping would invert the anterior projection that the pivot
    # selection exists to standardise.
    "flipud": 0.0,
    # RandAugment is the classification default; searching over the policy name
    # would confound the continuous magnitudes with a categorical switch.
    "auto_augment": "randaugment",
    # Ultralytics sets this to 0.0 only on the optimizer='auto' path, which is
    # never taken; pinned so bias parameters warm up with everything else.
    "warmup_bias_lr": 0.0,
}

# Ultralytics' operator constants (engine/tuner.py, 8.4.32).
PARENTS = 9
BLX_ALPHA = 0.2
MUTATION_PROBABILITY = 0.5
SIGMA = 0.2


def crossover(parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """BLX-alpha crossover; `parents` rows are [fitness, gene_1, ..., gene_n]."""
    weights = parents[:, 0] - parents[:, 0].min() + 1e-6
    if not np.isfinite(weights).all() or weights.sum() == 0:
        weights = np.ones_like(weights)
    chosen = rng.choice(len(parents), size=min(PARENTS, len(parents)), p=weights / weights.sum())
    genes = parents[chosen, 1:]
    lo, hi = genes.min(0), genes.max(0)
    span = hi - lo
    span = np.where(span == 0, rng.uniform(0.01, 0.1, span.shape), span)
    return rng.uniform(lo - BLX_ALPHA * span, hi + BLX_ALPHA * span)


def mutate(genes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gains = np.array([v[2] if len(v) == 3 else 1.0 for v in SEARCH_SPACE.values()])
    factors = np.ones(len(genes))
    while np.all(factors == 1):
        mask = rng.random(len(genes)) < MUTATION_PROBABILITY
        step = rng.standard_normal(len(genes)) * (SIGMA * gains)
        factors = np.where(mask, np.exp(step), 1.0).clip(0.25, 4.0)
    return genes * factors


def next_candidate(history: list[dict], rng: np.random.Generator) -> dict:
    ranked = sorted(history, key=lambda h: h["score"], reverse=True)[:PARENTS]
    parents = np.array([[h["score"]] + [h["hyp"][k] for k in SEARCH_SPACE] for h in ranked])
    genes = mutate(crossover(parents, rng), rng)
    return {k: round(float(min(max(g, bounds[0]), bounds[1])), 5)
            for g, (k, bounds) in zip(genes, SEARCH_SPACE.items())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=30, help="epochs per candidate per fold")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--model", default="yolo26n-cls.pt")
    parser.add_argument("--seed", type=int, default=paths.seed())
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="score on these folds only (smoke checks; not reportable)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = units.begin_unit(STAGE, units.TUNING_UNIT)
    trace_path = out_dir / "search_trace.json"

    folds = cv.make_folds()
    cv.verify_no_test_leakage(folds=folds)
    if args.folds:
        folds = [f for f in folds if f.index in args.folds]
        print(f"WARNING: scoring on folds {args.folds} only — not a reportable search.")

    history: list[dict] = []
    rng = np.random.default_rng(args.seed)
    if args.resume and trace_path.exists():
        saved = json.loads(trace_path.read_text(encoding="utf-8"))
        history = saved["history"]
        # Replay the generator so a resumed search draws what an uninterrupted one would.
        for done in range(1, len(history)):
            next_candidate(history[:done], rng)
        print(f"resuming from {len(history)} completed candidates")

    baseline = runner.load_hyp()
    print(f"search space: {len(SEARCH_SPACE)} parameters, {args.iterations} iterations, "
          f"{args.epochs} epochs x {len(folds)} folds each")
    print(f"estimated: {args.iterations * len(folds)} training runs\n")

    for iteration in range(len(history), args.iterations):
        # Candidate 0 is the documented baseline, so the search can never end up
        # reporting something worse than the configuration it started from.
        if iteration == 0:
            hyp, origin = {k: float(baseline[k]) for k in SEARCH_SPACE}, "baseline"
        else:
            hyp, origin = next_candidate(history, rng), "evolved"

        config = runner.TrainConfig(
            model=args.model, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
            seed=args.seed, hyp={**hyp, **FIXED},
        )

        tag = f"cand_{iteration:03d}"
        started = time.time()
        print(f"[{iteration + 1}/{args.iterations}] {origin}: lr0={hyp['lr0']:.5f} "
              f"momentum={hyp['momentum']:.3f} scale={hyp['scale']:.3f}", flush=True)

        try:
            result = cv_run.run_cv(config, out_dir / "candidates" / tag, task=cv.QUATERNARY,
                                   folds=folds, resume=False, verbose=False)
            summary = result.summary()
            score = summary["selection_metric"]
            accuracy = summary["out_of_fold_case_level"]["accuracy"]
            fold_scores = [f["best_top1"] for f in summary["folds"]]
            nan_folds = [f["fold"] for f in summary["folds"] if f["nan_val_loss_epochs"]]
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not end the search
            print(f"    FAILED: {exc}")
            score, accuracy, fold_scores, nan_folds = 0.0, 0.0, [], []

        history.append({
            "iteration": iteration,
            "origin": origin,
            "hyp": hyp,
            "score": score,
            "oof_case_accuracy": accuracy,
            "fold_top1_best_epoch": fold_scores,
            "nan_folds": nan_folds,
            "seconds": round(time.time() - started, 1),
        })

        best = max(history, key=lambda h: h["score"])
        flag = "  <-- best" if best["iteration"] == iteration else ""
        warn = f"  NaN in folds {nan_folds}" if nan_folds else ""
        print(f"    OOF case macro-F1 {score:.4f}   (best {best['score']:.4f}){flag}{warn}",
              flush=True)

        runner.write_json(trace_path, {
            "search_space": {k: list(v) for k, v in SEARCH_SPACE.items()},
            "fixed": FIXED,
            "operators": {"parents": PARENTS, "blx_alpha": BLX_ALPHA,
                          "mutation_probability": MUTATION_PROBABILITY, "sigma": SIGMA},
            "objective": "pooled out-of-fold case-level macro-F1",
            "epochs_per_candidate": args.epochs,
            "cv_folds": [f.index for f in folds],
            "seed": args.seed,
            "history": history,
        })

        # Only the best candidate's fold directories are kept; the trace holds
        # everything needed to reconstruct any other.
        for h in history:
            if h["iteration"] != best["iteration"]:
                shutil.rmtree(out_dir / "candidates" / f"cand_{h['iteration']:03d}", ignore_errors=True)

    best = max(history, key=lambda h: h["score"])
    tuned = {**best["hyp"], **FIXED}
    baseline_score = history[0]["score"]

    header = (
        "# Tuned hyperparameters — stage 5 output, consumed by stages 6 and 7.\n"
        "#\n"
        f"# Objective : pooled out-of-fold case-level macro-F1 = {best['score']:.4f}\n"
        f"# Found at  : iteration {best['iteration']} of {len(history)} ({best['origin']})\n"
        f"# Scored on : folds {[f.index for f in folds]} of the 117-subject pool\n"
        f"# Budget    : {args.epochs} epochs per fold, imgsz {args.imgsz}, batch {args.batch}\n"
        "#\n"
        "# Always used with a named optimizer (AdamW): under optimizer='auto'\n"
        "# Ultralytics discards lr0 and momentum.\n"
    )
    tuned_path = out_dir / "TUNED_HP.yaml"
    tuned_path.write_text(header + yaml.safe_dump(tuned, sort_keys=True), encoding="utf-8")

    units.write_unit(STAGE, units.TUNING_UNIT, {
        "iterations": len(history),
        "best_iteration": best["iteration"],
        "best_oof_case_macro_f1": best["score"],
        "baseline_oof_case_macro_f1": baseline_score,
        "gain_over_baseline_pp": (best["score"] - baseline_score) * 100,
        "folds_run": [f.index for f in folds],
    }, {"tuned": tuned, "trace": "search_trace.json"})

    print(f"\n{'=' * 64}\nbest candidate: iteration {best['iteration']} ({best['origin']})")
    print(f"  objective   {best['score']:.4f}")
    print(f"  baseline    {baseline_score:.4f}  (delta {(best['score'] - baseline_score) * 100:+.2f} pp)")
    for key in sorted(tuned):
        print(f"    {key:18s} {tuned[key]}")
    print(f"\nwritten: {tuned_path}")

    if best["score"] - baseline_score < 0.005:
        print("\nNOTE: the search gained less than half a point over the documented")
        print("      baseline. Report Table 9 as the configuration used, not as a")
        print("      demonstrated improvement.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
