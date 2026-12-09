"""Build each stage's table from its finished units.

Units are written independently, on whichever machine ran them
(protocol/units.py). Nothing a stage script writes is a table; the tables are
built here, from every `results/<stage>/<unit>/unit.json` present, so units run
on three machines merge by copying their directories into one tree.

For every table this reports which expected units are missing, which ran fewer
than five folds (smoke runs), and which were produced on a dirty tree or in an
environment that differed from its lock. Such units are listed, never silently
dropped or silently included.

    python code/protocol/aggregate.py --stage 2
    python code/protocol/aggregate.py --all
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from protocol import cv_run, metrics, paths, runner, units, voting

ALL_FOLDS = [1, 2, 3, 4, 5]


def provenance(finished: dict[str, dict], stage: int) -> dict:
    """Completeness and fingerprint issues across a stage's units."""
    expected = units.expected(stage)
    issues = {}
    for name, unit in finished.items():
        problems = []
        folds = unit["row"].get("folds_run")
        if folds is not None and folds != ALL_FOLDS:
            problems.append(f"ran folds {folds} only")
        commits = set()
        for fp in unit.get("fingerprints", []):
            commits.add(fp["code"].get("commit"))
            if fp["code"].get("commit") is None:
                problems.append("not run from a git checkout")
            if fp["code"].get("dirty"):
                problems.append("run on a dirty tree")
            if not fp["packages"]["matches_lock"]:
                problems.append("environment differed from its lock")
            if "dataset" in fp and fp["dataset"].get("matches_reference") is False:
                problems.append("dataset differed from envs/dataset.sha256")
            if "models" in fp and not fp["models"]["all_match"]:
                problems.append("model files differed from envs/models.sha256")
        if len(commits) > 1:
            problems.append(f"spans {len(commits)} commits")
        if problems:
            issues[name] = sorted(set(problems))
    return {
        "missing": [u for u in expected if u not in finished],
        "unexpected": sorted(set(finished) - set(expected)) if expected else [],
        "issues": issues,
        "commits": sorted({fp["code"].get("commit") or "none"
                           for u in finished.values() for fp in u.get("fingerprints", [])}),
        "machines": sorted({fp.get("machine") or "unset"
                            for u in finished.values() for fp in u.get("fingerprints", [])}),
        "complete": all(u in finished for u in expected) and not issues,
    }


def print_provenance(prov: dict) -> None:
    print(f"\n  commits: {prov['commits']}   machines: {prov['machines']}")
    if prov["missing"]:
        print(f"  MISSING units: {prov['missing']}")
    for name, problems in prov["issues"].items():
        print(f"  NOTE {name}: {'; '.join(problems)}")
    print(f"  complete: {prov['complete']}")


def ci(pair) -> str:
    return f"[{pair[0]:.3f}, {pair[1]:.3f}]"


# --- stage 2 -----------------------------------------------------------------------

def stage2(finished: dict) -> dict:
    rows = sorted((u["row"] for u in finished.values()),
                  key=lambda r: r["oof_case_macro_f1"], reverse=True)
    print(f"\n{'=' * 96}\nTable 5 — architecture benchmark, 5-fold CV over the 117-subject pool "
          f"(ranked by case macro-F1)\n{'=' * 96}")
    print(f"{'':2}{'architecture':>18} {'params':>9} {'macro-F1':>9} {'95% CI':>16} "
          f"{'case acc':>9} {'95% CI':>16} {'image acc':>10}")
    for row in rows:
        mark = "*" if row.get("selected", row.get("predeclared")) else ""
        print(f"{mark:2}{row['arch']:>18} {row['parameters'] / 1e6:>8.2f}M "
              f"{row['oof_case_macro_f1']:>9.4f} {ci(row['oof_case_macro_f1_ci95']):>16} "
              f"{row['oof_case_accuracy']:>9.4f} {ci(row['oof_case_accuracy_ci95']):>16} "
              f"{row['oof_image_accuracy']:>10.4f}")
    print(f"\n  * {units.SELECTED_ARCHITECTURE}: selected by this screening and carried into "
          f"stages 3-7.")

    reference = units.SELECTED_ARCHITECTURE
    others = [r["arch"] for r in rows if r["arch"] != reference]
    paired = paired_against(2, reference, others) if reference in finished and others else {}
    if paired:
        print(f"\n  each architecture against {reference}, paired on the same out-of-fold cases "
              f"(Holm-adjusted across {len(others)} comparisons)")
        print(f"{'':2}{'architecture':>18} {'dF1':>8} {'95% CI':>16} {'p':>7} {'p Holm':>7} "
              f"{'McNemar':>9} {'p':>7} {'p Holm':>7}")
        for name in others:
            t = paired[name]
            if "error" in t:
                print(f"{'':2}{name:>18}  not comparable: {t['error']}")
                continue
            print(f"{'':2}{name:>18} {t['macro_f1_difference']:>+8.4f} "
                  f"{ci(t['macro_f1_difference_ci95']):>16} {t['p_bootstrap']:>7.4f} "
                  f"{t['p_bootstrap_holm']:>7.4f} "
                  f"{t['a_right_b_wrong']:>4}/{t['a_wrong_b_right']:<4} {t['p_mcnemar']:>7.4f} "
                  f"{t['p_mcnemar_holm']:>7.4f}")
        print(f"  dF1 = architecture minus {reference}; McNemar = cases only the architecture "
              f"got right / cases only {reference} got right.")
    return {"table": "Table 5", "ranked_by": "out-of-fold case-level macro-F1",
            "selected": units.SELECTED_ARCHITECTURE, "rows": rows,
            "paired_vs_selected": paired}


def oof_cases(stage: int, unit: str):
    """(subject, true, predicted) per case, from a unit's pooled out-of-fold predictions."""
    path = paths.results(units.STAGE_DIRS[stage]) / unit / "oof_predictions.npz"
    records, class_names = cv_run.load_oof(path)
    return list(voting.case_predictions(voting.aggregate_cases(records))), class_names


def paired_against(stage: int, reference: str, others: list[str]) -> dict:
    """Each unit tested against `reference` on the same cases; Holm across the family.

    Units are paired case by case because every unit of a stage predicts the same
    pool subjects out of fold, on the same folds.
    """
    reference_cases, class_names = oof_cases(stage, reference)
    tests = {}
    for name in others:
        try:
            cases, _ = oof_cases(stage, name)
            tests[name] = metrics.paired_comparison(cases, reference_cases, len(class_names),
                                                    seed=paths.seed())
        except (OSError, ValueError) as exc:
            tests[name] = {"error": str(exc)}
    valid = {n: t for n, t in tests.items() if "error" not in t}
    for key in ("p_bootstrap", "p_mcnemar"):
        for name, adjusted in metrics.holm({n: t[key] for n, t in valid.items()}).items():
            valid[name][f"{key}_holm"] = adjusted
    return tests


# --- stage 3 -----------------------------------------------------------------------

def stage3(finished: dict) -> dict:
    """Stage 3 as the article reports it: fixed split, image-level test metrics.

    An earlier cross-validated run of the same grid (original plan, superseded)
    is not part of this release; see the repository history, commit aadfa86.
    """
    rows = [u["row"] for u in finished.values() if "test_accuracy" in u["row"]]
    for task in units.TASKS:
        subset = sorted((r for r in rows if r["task"] == task),
                        key=lambda r: r["test_accuracy"], reverse=True)
        if not subset:
            continue
        print(f"\n{'=' * 84}\n{task}: size x augmentation, test partition (image level)\n{'=' * 84}")
        print(f"{'scale':>8} {'condition':>10} {'accuracy':>9} {'correct':>9} {'macro-F1':>9}")
        for r in subset:
            print(f"{r['scale']:>8} {r['condition']:>10} {r['test_accuracy']:>9.4f} "
                  f"{r['test_correct']:>4}/{r['test_total']:<4} {r['macro_f1']:>9.4f}")
    return {"table": "Tables 6-8 / Figure 4 (test partition)",
            "rows": sorted(rows, key=lambda r: r["cell"])}


# --- stage 5 -----------------------------------------------------------------------

def stage5(finished: dict) -> dict:
    unit = finished.get(units.TUNING_UNIT)
    if unit is None:
        return {"table": "Table 9", "rows": []}
    row = unit["row"]
    print(f"\nTable 9 — genetic search: best of {row['iterations']} at iteration "
          f"{row['best_iteration']}, OOF case macro-F1 {row['best_oof_case_macro_f1']:.4f} "
          f"(baseline {row['baseline_oof_case_macro_f1']:.4f}, "
          f"{row['gain_over_baseline_pp']:+.2f} pp)")
    for key, value in sorted(unit["detail"]["tuned"].items()):
        print(f"    {key:18s} {value}")
    return {"table": "Table 9", "row": row, "tuned": unit["detail"]["tuned"]}


# --- stage 6 -----------------------------------------------------------------------

def stage6(finished: dict) -> dict:
    print(f"\n{'=' * 84}\nTable 10 — cross-validation of the final configuration\n{'=' * 84}")
    out = {"table": "Table 10", "rows": {}}
    for name in units.WEIGHTING_UNITS:
        if name not in finished:
            continue
        row = finished[name]["row"]
        best, last = row["fold_mean_best_epoch"], row["fold_mean_fixed_endpoint"]
        print(f"\n  {name} ({'Equation 2' if row['equation_2'] else 'unweighted'})")
        print(f"    fold Top-1, best epoch     {best['mean']:.4f} ± {best['sd_ddof1']:.4f}  "
              f"t-CI {ci(best['ci95'])}")
        print(f"    fold Top-1, fixed endpoint {last['mean']:.4f} ± {last['sd_ddof1']:.4f}  "
              f"t-CI {ci(last['ci95'])}")
        print(f"    OOF case macro-F1          {row['oof_case_macro_f1']:.4f}  "
              f"{ci(row['oof_case_macro_f1_ci95'])}")
        print(f"    OOF case accuracy          {row['oof_correct']}/{row['oof_total']} = "
              f"{row['oof_case_accuracy']:.4f}  {ci(row['oof_case_accuracy_ci95'])}")
        out["rows"][name] = row
    return out


# --- stage 7 -----------------------------------------------------------------------

def stage7(finished: dict) -> dict:
    rows = sorted((u["row"] for u in finished.values()), key=lambda r: r["seed"])
    print(f"\n{'=' * 84}\nTable 11 — final model on the test partition, by seed\n{'=' * 84}")
    print(f"{'seed':>6} {'macro-F1':>9} {'95% CI':>16} {'case acc':>9} {'95% CI':>16} {'image acc':>10}")
    for r in rows:
        mark = "  <- delivered" if r["delivered"] else ""
        print(f"{r['seed']:>6} {r['test_case_macro_f1']:>9.4f} {ci(r['test_case_macro_f1_ci95']):>16} "
              f"{r['test_case_accuracy']:>9.4f} {ci(r['test_case_accuracy_ci95']):>16} "
              f"{r['test_image_accuracy']:>10.4f}{mark}")
    distribution = {}
    if len(rows) > 1:
        for key in ("test_case_macro_f1", "test_case_accuracy", "test_image_accuracy"):
            values = [r[key] for r in rows]
            distribution[key] = {"mean": float(np.mean(values)), "sd_ddof1": metrics.sample_sd(values),
                                 "min": min(values), "max": max(values), "n_seeds": len(values)}
        d = distribution["test_case_macro_f1"]
        print(f"\n  across {d['n_seeds']} seeds: case macro-F1 {d['mean']:.4f} ± {d['sd_ddof1']:.4f} "
              f"(range {d['min']:.4f}–{d['max']:.4f})")
    return {"table": "Table 11", "delivered_seed": units.DELIVERED_SEED, "rows": rows,
            "seed_distribution": distribution}


BUILDERS = {2: stage2, 3: stage3, 5: stage5, 6: stage6, 7: stage7}
OUTPUT_NAMES = {2: "table2.json", 3: "grid.json", 5: "table6.json", 6: "table7.json", 7: "table8.json"}


def aggregate(stage: int) -> dict | None:
    finished = units.load_units(stage)
    if not finished:
        print(f"\nstage {stage}: no finished units under {paths.portable(str(paths.results(units.STAGE_DIRS[stage])))}")
        return None
    table = BUILDERS[stage](finished)
    table["provenance"] = provenance(finished, stage)
    print_provenance(table["provenance"])
    out = paths.results(units.STAGE_DIRS[stage]) / OUTPUT_NAMES[stage]
    runner.write_json(out, table)
    print(f"  written: {paths.portable(str(out))}")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, choices=sorted(BUILDERS), nargs="+")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    stages = sorted(BUILDERS) if args.all else (args.stage or [])
    if not stages:
        parser.error("pass --stage N [...] or --all")
    for stage in stages:
        aggregate(stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
