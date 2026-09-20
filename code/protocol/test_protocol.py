"""Tests for the shared protocol. Run directly, no pytest:

    python code/protocol/test_protocol.py

Each test guards a specific way a number could come out wrong, and the
docstring says which. A failure here means a downstream number would be wrong
rather than merely absent, so this runs before any GPU time is spent.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from protocol import cv_harness as cv
from protocol import dataset as ds
from protocol import metrics, paths, voting

FAILURES: list[str] = []


def check(condition, message):
    if not condition:
        raise AssertionError(message)


# --- fold integrity ---------------------------------------------------------

def test_folds_split_subjects_not_images():
    """A subject's 22 projections are not 22 independent samples."""
    for fold in cv.make_folds():
        train = {p.name for p in fold.train_subjects}
        val = {p.name for p in fold.val_subjects}
        check(not (train & val), f"{fold.name}: subject in both train and val: {train & val}")


def test_each_pool_subject_held_out_exactly_once():
    """Out-of-fold predictions require every subject scored exactly once."""
    counts: dict[str, int] = {}
    for fold in cv.make_folds():
        for p in fold.val_subjects:
            counts[p.name] = counts.get(p.name, 0) + 1
    wrong = {k: v for k, v in counts.items() if v != 1}
    check(not wrong, f"subjects held out {wrong} times")


def test_no_test_subject_in_any_fold():
    """The held-out partition is opened once, in stage 7, and never before."""
    cv.verify_no_test_leakage()


def test_folds_are_deterministic():
    """Same corpus and seed must give the same folds on any machine.

    Directories are enumerated in sorted order; filesystem order differs between
    machines and would hand a reader different folds from the same seed.
    """
    a = cv.make_folds(seed=42)
    b = cv.make_folds(seed=42)
    for fa, fb in zip(a, b):
        check(
            [p.name for p in fa.val_subjects] == [p.name for p in fb.val_subjects],
            f"{fa.name} differs between two identical calls",
        )


def test_folds_are_sex_stratified():
    """Stratification is what lets fold variance be attributed to which
    subjects a fold got, rather than to how many females it got."""
    fractions = []
    for fold in cv.make_folds():
        n_f = int((fold.val_sexes == "Feminino").sum())
        fractions.append(n_f / len(fold.val_sexes))
    spread = max(fractions) - min(fractions)
    check(spread < 0.10, f"female fraction varies by {spread:.3f} across folds")


# --- corpus conventions -----------------------------------------------------

def test_validate_subject_id_rejects_underscore():
    """Case grouping splits on the first '_'; an underscore in the ID doubles
    the case count silently."""
    try:
        ds.validate_subject_id("12F_A")
    except ds.CorpusError:
        return
    raise AssertionError("underscore in subject ID was accepted")


def test_no_corpus_subject_contains_underscore():
    """The live corpus must satisfy the rule, not just the validator."""
    for split in ("train", "val", "test"):
        subjects, _ = ds.collect_subjects(paths.data(), splits=(split,))
        bad = [p.name for p in subjects if "_" in p.name]
        check(not bad, f"{split}: subjects with '_': {bad}")


def test_normalize_region():
    check(ds.normalize_region("Crânio") == ("Crânio", ""), "plain region")
    check(ds.normalize_region("Crânio_2") == ("Crânio", "_2"), "suffixed region")
    check(ds.normalize_region("Pelve") == ("Pelve", ""), "plain pelvis")
    check(ds.normalize_region("Outro") is None, "unknown region should be None")


def test_case_id_survives_a_space_in_the_subject_id():
    """A qualified subject ID uses a space (`12F A`), precisely so the first '_' split
    still returns the whole subject ID."""
    name = ds.flat_filename("12F A", "", "65688230.png")
    check(name == "12F A_65688230.png", f"unexpected flat name {name}")
    check(ds.case_id(name) == "12F A", f"case_id gave {ds.case_id(name)!r}")


def test_region_suffix_does_not_split_a_case():
    """A second acquisition of the same region is the same case."""
    name = ds.flat_filename("12F B", "_2", "123.png")
    check(ds.case_id(name) == "12F B", f"case_id gave {ds.case_id(name)!r}")


# --- Equation 1: soft voting ------------------------------------------------

def test_soft_voting_differs_from_majority_vote():
    """Equation 1 averages probabilities, not labels.

    Three projections: two weakly wrong, one strongly right. Majority voting
    over labels gets this case wrong; probability fusion gets it right. That
    difference is the entire justification for Eq. 1.
    """
    probs = [
        np.array([0.45, 0.55]),   # weakly class 1
        np.array([0.45, 0.55]),   # weakly class 1
        np.array([0.95, 0.05]),   # strongly class 0
    ]
    majority = np.bincount([int(np.argmax(p)) for p in probs]).argmax()
    fused = int(np.argmax(np.mean(probs, axis=0)))
    check(majority == 1, "majority vote should pick class 1 here")
    check(fused == 0, "probability fusion should pick class 0 here")


def test_case_aggregation_and_confusion():
    records = [
        (0, "10F", np.array([0.9, 0.1, 0.0, 0.0])),
        (0, "10F", np.array([0.8, 0.2, 0.0, 0.0])),
        (1, "4M", np.array([0.6, 0.4, 0.0, 0.0])),   # wrong: true 1, predicted 0
    ]
    means = voting.aggregate_cases(records)
    check(len(means) == 2, f"expected 2 cases, got {len(means)}")
    conf = voting.case_confusion(means, n_classes=4)
    check(conf[0, 0] == 1, "10F should be correct")
    check(conf[1, 0] == 1, "4M should be counted as true 1, predicted 0")


# --- Equation 2: weighted loss ---------------------------------------------

def _class_tree(counts: dict[str, int]) -> Path:
    tmp = Path(tempfile.mkdtemp())
    for name, n in counts.items():
        d = tmp / name
        d.mkdir()
        for i in range(n):
            (d / f"{i}.png").touch()
    return tmp


def test_class_weights_are_equation_two():
    """The weights must be w_i = N / (C * n_i) exactly — no rescaling, no exponent."""
    from protocol import weighted_loss

    counts = {"a": 100, "b": 300}
    tmp = _class_tree(counts)
    try:
        names, weights = weighted_loss.class_weights(tmp)
        total, n_cls = sum(counts.values()), len(counts)
        for name, got in zip(names, weights):
            want = total / (n_cls * counts[name])
            check(abs(got - want) < 1e-12, f"{name}: weight {got} != Eq. 2 value {want}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_equation_two_keeps_the_loss_scale():
    """Equation 2's count-weighted mean is exactly 1, which is what makes torch's
    weighted-mean reduction and Keras' class_weight agree on the loss scale — and
    therefore on the effective learning rate — across the stage-2 arms."""
    from protocol import weighted_loss

    for counts in ([50, 150, 300], [77, 176, 77, 176], [1, 999]):
        weights = weighted_loss.equation_2(counts)
        mean = sum(c * w for c, w in zip(counts, weights)) / sum(counts)
        check(abs(mean - 1.0) < 1e-12, f"counts {counts}: count-weighted mean {mean}, not 1.0")


def test_minority_class_gets_more_weight():
    from protocol import weighted_loss

    tmp = _class_tree({"rare": 10, "common": 90})
    try:
        names, weights = weighted_loss.class_weights(tmp)
        w = dict(zip(names, weights))
        check(w["rare"] > w["common"], f"rare {w['rare']} should exceed common {w['common']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --- metrics ----------------------------------------------------------------

def test_wilson_interval_brackets_the_estimate():
    """At n = 46 a high accuracy still has a wide interval, and it must be reported."""
    low, high = metrics.wilson_interval(44, 46)
    check(low < 44 / 46 < high, "interval must contain the point estimate")
    check(0.84 < low < 0.87, f"lower bound {low:.4f} outside expected range")
    check(0.98 < high < 0.99, f"upper bound {high:.4f} outside expected range")


def test_wilson_handles_small_denominators():
    """Per-class denominators on the test partition are single digits."""
    low, high = metrics.wilson_interval(5, 7)
    check(0.0 < low < 5 / 7 < high < 1.0, f"degenerate interval [{low}, {high}]")
    check(high - low > 0.4, "interval at n=7 should be very wide")


def test_per_class_orientation():
    """Rows are true, columns predicted. Getting this backwards silently swaps
    precision and recall."""
    conf = np.array([[8, 2], [1, 9]])   # class 0: 8 right / 2 wrong
    stats = metrics.per_class(conf)
    check(abs(stats["recall"][0] - 0.8) < 1e-9, f"recall[0] = {stats['recall'][0]}")
    check(abs(stats["precision"][0] - 8 / 9) < 1e-9, f"precision[0] = {stats['precision'][0]}")


def test_sample_sd_uses_ddof_one():
    """Fold SDs are sample SDs; ddof=0 would understate them by ~11% at k = 5."""
    values = [93.47, 84.53, 96.73, 86.10, 93.81]
    sd = metrics.sample_sd(values)
    check(abs(sd - float(np.std(values, ddof=1))) < 1e-12, f"sd {sd} is not ddof=1")


def test_bootstrap_macro_f1_is_seeded_and_brackets():
    """The macro-F1 interval must be reproducible from its seed and contain the
    point estimate; resampling is by subject, so a subject's two cases move together."""
    rng = np.random.default_rng(0)
    cases = []
    for i in range(60):
        true = int(rng.integers(0, 4))
        pred = true if rng.random() < 0.8 else int(rng.integers(0, 4))
        cases.append((f"{i}F", true, pred))
    a = metrics.bootstrap_macro_f1(cases, 4, reps=300, seed=42)
    b = metrics.bootstrap_macro_f1(cases, 4, reps=300, seed=42)
    check(a == b, f"same seed gave {a} and {b}")
    confusion = np.zeros((4, 4), dtype=int)
    for _s, t, p in cases:
        confusion[t, p] += 1
    point = metrics.per_class(confusion)["macro_f1"]
    check(a[0] <= point <= a[1], f"interval {a} does not contain {point:.4f}")


def _paired_cases(accuracy: float, seed: int):
    """Two cases per subject (skull and pelvis), predictions right with `accuracy`."""
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(80):
        for true in ((0, 2) if i % 3 == 0 else (1, 3)):
            pred = true if rng.random() < accuracy else (true + 1) % 4
            cases.append((f"{i}M", true, pred))
    return cases


def test_paired_comparison_of_identical_predictions_finds_nothing():
    """A model compared with itself differs by exactly zero, at p = 1."""
    cases = _paired_cases(0.8, seed=1)
    t = metrics.paired_comparison(cases, cases, 4, reps=300, seed=42)
    check(t["macro_f1_difference"] == 0.0, f"difference {t['macro_f1_difference']}")
    check(t["p_bootstrap"] == 1.0 and t["p_mcnemar"] == 1.0, f"p values {t['p_bootstrap']}, {t['p_mcnemar']}")


def test_paired_comparison_detects_a_clear_difference():
    """A much better model is found better, and the interval of the difference
    contains the observed difference."""
    good, poor = _paired_cases(0.95, seed=2), _paired_cases(0.55, seed=3)
    t = metrics.paired_comparison(good, poor, 4, reps=500, seed=42)
    lo, hi = t["macro_f1_difference_ci95"]
    check(t["macro_f1_difference"] > 0, f"difference {t['macro_f1_difference']}")
    check(lo <= t["macro_f1_difference"] <= hi, f"interval [{lo}, {hi}] misses the estimate")
    check(lo > 0 and t["p_bootstrap"] < 0.01, f"interval [{lo}, {hi}], p {t['p_bootstrap']}")
    check(t["p_mcnemar"] < 0.01, f"McNemar p {t['p_mcnemar']}")


def test_paired_comparison_refuses_different_cases():
    """Pairing is only valid on the same cases; anything else must fail loudly."""
    cases = _paired_cases(0.8, seed=1)
    try:
        metrics.paired_comparison(cases, cases[:-1], 4, reps=10)
    except ValueError:
        return
    raise AssertionError("different case sets were compared without complaint")


def test_mcnemar_exact_matches_the_binomial():
    check(abs(metrics.mcnemar_exact(10, 0) - 2 * 0.5 ** 10) < 1e-12, "10 vs 0")
    check(abs(metrics.mcnemar_exact(1, 5) - 2 * 7 / 64) < 1e-12, "1 vs 5")
    check(metrics.mcnemar_exact(3, 3) == 1.0 and metrics.mcnemar_exact(0, 0) == 1.0, "ties give p = 1")


def test_holm_adjustment():
    adjusted = metrics.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    expected = {"a": 0.03, "b": 0.06, "c": 0.06}
    check(all(abs(adjusted[k] - v) < 1e-12 for k, v in expected.items()), f"got {adjusted}")


# --- reproducibility and portability ------------------------------------------

def test_portable_removes_machine_paths():
    """Everything written to results/ is merged across machines and committed, so
    it must not carry one machine's directory layout."""
    import os

    root = os.environ["IML_ROOT"]
    text = f'{{"model": "{root}/models/yolo26n-cls.pt", "work": "{paths.work()}/cv/x"}}'
    out = paths.portable(text)
    check(root not in out, f"machine path survived: {out}")
    check("$IML_WORK/cv/x" in out, f"IML_WORK not rendered as a placeholder: {out}")


def test_genetic_operators_are_seeded():
    """Stage 5 must draw the same candidates from the same seed, on any machine."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "5_hyperparameter_optimization" / "tune_cv.py"
    spec = importlib.util.spec_from_file_location("tune_cv", path)
    tune_cv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tune_cv)

    history = [{"score": s, "hyp": {k: (lo + hi) / 2 * (1 + 0.1 * i) for k, (lo, hi, *_) in
                                     tune_cv.SEARCH_SPACE.items()}}
               for i, s in enumerate((0.70, 0.74, 0.72))]
    draw = lambda: tune_cv.next_candidate(history, np.random.default_rng(42))
    first, second = draw(), draw()
    check(first == second, "same seed produced different candidates")
    for key, (lo, hi, *_) in tune_cv.SEARCH_SPACE.items():
        check(lo <= first[key] <= hi, f"{key}={first[key]} outside [{lo}, {hi}]")


def test_declared_seeds_include_the_delivered_one():
    from protocol import units

    check(units.DELIVERED_SEED in units.FINAL_SEEDS, "delivered seed not among the declared seeds")
    check(len(set(units.FINAL_SEEDS)) == 5, "five distinct final seeds are declared")


# --- audit fields -------------------------------------------------------------

def test_effective_lr0_survives_early_stopping():
    """The recovered lr0 is the evidence that the named optimizer took effect, so it
    must read the same whether or not early stopping cut the run short. Ultralytics
    anneals over the requested budget; inverting with the length of the truncated
    trace reports a rate an order of magnitude high — indistinguishable from the
    silent override this field exists to detect."""
    from protocol import runner

    lr0, lrf, scheduled = 0.00125, 0.0199, 300
    tmp = Path(tempfile.mkdtemp())
    try:
        for stopped_at in (300, 261, 128, 126):
            (tmp / "args.yaml").write_text(
                f"epochs: {scheduled}\nlrf: {lrf}\nwarmup_epochs: 3.0\nlr0: {lr0}\n",
                encoding="utf-8")
            rows = ["epoch,metrics/accuracy_top1,val/loss,lr/pg0"]
            for epoch in range(1, stopped_at + 1):
                anneal = max(1 - (epoch - 1) / scheduled, 0.0) * (1 - lrf) + lrf
                rows.append(f"{epoch},0.9,0.3,{lr0 * anneal:.12g}")
            (tmp / "results.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

            summary = runner.epoch_summary(tmp / "results.csv")
            recovered = summary["effective_lr0"]
            check(abs(recovered - lr0) / lr0 < 1e-6,
                  f"stopped at {stopped_at}/{scheduled}: recovered lr0 {recovered:.6g}, configured {lr0}")
            check(summary["scheduled_epochs"] == scheduled,
                  f"budget recorded as {summary['scheduled_epochs']}, args.yaml says {scheduled}")
    finally:
        shutil.rmtree(tmp)


def test_package_inventory_ignores_vendored_copies():
    """setuptools bundles its own packaging, zipp and eight more under `_vendor`.
    Importing it — or distutils — puts that tree on sys.path, and an inventory that
    counts those copies invents an environment drift that never happened: units run
    later in the same process would be flagged against a lock nothing changed."""
    from protocol import fingerprint

    before = fingerprint.installed()
    import distutils  # noqa: F401 - routed to setuptools by the precedence hook
    import setuptools  # noqa: F401
    after = fingerprint.installed()

    check(before == after,
          "importing setuptools changed the inventory: "
          f"{ {k: (before.get(k), after.get(k)) for k in set(before) ^ set(after) | {k for k in before if before.get(k) != after.get(k)}} }")


# --- runner -----------------------------------------------------------------

def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for test in tests:
        name = test.__name__
        try:
            test()
        except Exception as exc:  # noqa: BLE001 - a failing test must not stop the suite
            FAILURES.append(f"{name}: {exc}")
            print(f"  FAIL  {name}\n          {exc}")
        else:
            passed += 1
            print(f"  ok    {name}")

    print(f"\n{passed}/{len(tests)} passed")
    if FAILURES:
        print(f"{len(FAILURES)} FAILED")
        return 1
    print("VERDICT: protocol is sound")
    return 0


if __name__ == "__main__":
    sys.exit(main())
