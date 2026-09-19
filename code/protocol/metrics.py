"""Metrics and intervals.

Every headline number produced by this pipeline carries an interval rather than
standing as a bare point estimate. Three kinds are needed and they are not
interchangeable:

  * Wilson, for a proportion measured once on a fixed set (test-case accuracy,
    a per-class recall).
  * Student-t across folds, for a mean of k correlated fold estimates.
  * Subject-level bootstrap, for macro-F1, which is not a proportion.

Differences between two configurations scored on the same cases are tested on
the pairs (`paired_comparison`), not read off two separate intervals.

The t-interval understates the true uncertainty, because folds share training
data and are therefore not independent (Bengio & Grandvalet 2004). That caveat
belongs in the caption, not in the code, but it is the reason the two are kept
distinct here rather than collapsed into one helper.
"""

from __future__ import annotations

import math

import numpy as np

# Two-sided 95% Student-t critical values, indexed by degrees of freedom.
# k=5 folds -> df=4 -> 2.776. Kept as a table so no scipy import is needed for
# the common case; scipy is used when df falls outside it.
_T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
              6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation, which is badly behaved near 0 and 1
    and at small n — and n here is 46 test cases, or single-digit class counts.
    """
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def t_interval(values, confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean and Student-t interval across folds.

    Returns (mean, low, high). Uses the sample standard deviation (ddof=1),
    pinned deliberately: ddof=0 understates the spread of five folds by ~11%.
    """
    arr = np.asarray(list(values), dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return (mean, mean, mean)
    sd = float(arr.std(ddof=1))
    df = n - 1
    if confidence == 0.95 and df in _T_CRIT_95:
        t = _T_CRIT_95[df]
    else:
        from scipy import stats
        t = float(stats.t.ppf(0.5 + confidence / 2, df))
    margin = t * sd / math.sqrt(n)
    return (mean, mean - margin, mean + margin)


def sample_sd(values) -> float:
    """Sample standard deviation, ddof=1. The convention for the whole study."""
    arr = np.asarray(list(values), dtype=float)
    return float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def per_class(confusion: np.ndarray) -> dict:
    """Precision, recall and F1 per class, plus macro averages.

    `confusion` is rows = true, columns = predicted. Ultralytics stores the
    transpose, so callers reading a YOLO confusion matrix must transpose first —
    getting this backwards silently swaps precision and recall.
    """
    confusion = np.asarray(confusion, dtype=float)
    tp = np.diag(confusion)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)

    support = confusion.sum(axis=1)
    total = confusion.sum()
    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.astype(int).tolist(),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "correct": int(tp.sum()),
        "total": int(total),
    }


def summarize(confusion: np.ndarray, class_names: list[str]) -> dict:
    """Per-class metrics with Wilson intervals on each class recall.

    The per-class interval is what makes a claim like "recall 5/7" readable: the
    point estimate is 71.4% and the interval runs from roughly 36% to 92%, which
    is the honest width at that denominator.
    """
    stats = per_class(confusion)
    confusion = np.asarray(confusion)
    classes = {}
    for i, name in enumerate(class_names):
        correct = int(confusion[i, i])
        support = int(confusion[i].sum())
        low, high = wilson_interval(correct, support)
        classes[name] = {
            "precision": stats["precision"][i],
            "recall": stats["recall"][i],
            "f1": stats["f1"][i],
            "correct": correct,
            "support": support,
            "recall_ci95": [low, high],
        }
    overall_low, overall_high = wilson_interval(stats["correct"], stats["total"])
    return {
        "per_class": classes,
        "macro_precision": stats["macro_precision"],
        "macro_recall": stats["macro_recall"],
        "macro_f1": stats["macro_f1"],
        "accuracy": stats["accuracy"],
        "correct": stats["correct"],
        "total": stats["total"],
        "accuracy_ci95": [overall_low, overall_high],
    }


def bootstrap_macro_f1(cases, n_classes: int, reps: int = 2000, seed: int = 42,
                       confidence: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for case-level macro-F1.

    `cases` is an iterable of (subject_id, true_index, predicted_index). Subjects,
    not cases, are resampled: a subject's skull and pelvis are two cases but not
    two independent observations, so resampling cases would understate the
    interval. The generator is seeded, so the interval is reproducible.
    """
    by_subject: dict[str, list[tuple[int, int]]] = {}
    for subject, true_idx, pred_idx in cases:
        by_subject.setdefault(subject, []).append((int(true_idx), int(pred_idx)))
    subjects = sorted(by_subject)
    if not subjects:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    values = np.empty(reps)
    for r in range(reps):
        confusion = np.zeros((n_classes, n_classes), dtype=int)
        for i in rng.integers(0, len(subjects), size=len(subjects)):
            for true_idx, pred_idx in by_subject[subjects[i]]:
                confusion[true_idx, pred_idx] += 1
        values[r] = per_class(confusion)["macro_f1"]
    tail = (1 - confidence) / 2 * 100
    return (float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail)))


def mcnemar_exact(a_right_b_wrong: int, a_wrong_b_right: int) -> float:
    """Two-sided exact McNemar test: binomial on the discordant pairs, p = 0.5."""
    n = a_right_b_wrong + a_wrong_b_right
    if n == 0:
        return 1.0
    k = min(a_right_b_wrong, a_wrong_b_right)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_comparison(cases_a, cases_b, n_classes: int, reps: int = 2000, seed: int = 42,
                      confidence: float = 0.95) -> dict:
    """Is configuration A different from B, scored on the same cases?

    `cases_a` and `cases_b` are iterables of (subject_id, true_index,
    predicted_index) over the same cases — the out-of-fold predictions of two
    configurations on one set of folds. Two separate intervals that overlap do
    not show that two models are equivalent, and two that do not overlap
    overstate the evidence; the difference has to be tested on the pairs.

      * **macro-F1**: paired subject-level bootstrap. Subjects are resampled once
        per replicate and both prediction sets are scored on that same resample,
        so the interval is the interval of the difference. p is two-sided, by
        inverting the percentile interval.
      * **accuracy**: exact McNemar test on the discordant cases. It treats cases
        as independent, although a subject's skull and pelvis are not quite; the
        bootstrap does not make that assumption.
    """
    a = {(s, int(t)): int(p) for s, t, p in cases_a}
    b = {(s, int(t)): int(p) for s, t, p in cases_b}
    if a.keys() != b.keys():
        raise ValueError(f"the two prediction sets cover different cases "
                         f"({len(a.keys() - b.keys())} only in A, {len(b.keys() - a.keys())} only in B)")

    subjects = sorted({s for s, _ in a})
    index = {s: i for i, s in enumerate(subjects)}
    # Per-subject confusion contributions, so a replicate is one weighted sum.
    stack_a = np.zeros((len(subjects), n_classes, n_classes), dtype=np.int64)
    stack_b = np.zeros_like(stack_a)
    for (s, t), pred in a.items():
        stack_a[index[s], t, pred] += 1
        stack_b[index[s], t, b[(s, t)]] += 1

    f1_a = per_class(stack_a.sum(axis=0))["macro_f1"]
    f1_b = per_class(stack_b.sum(axis=0))["macro_f1"]

    rng = np.random.default_rng(seed)
    diffs = np.empty(reps)
    for r in range(reps):
        weight = np.bincount(rng.integers(0, len(subjects), size=len(subjects)),
                             minlength=len(subjects))
        diffs[r] = (per_class(np.tensordot(weight, stack_a, axes=1))["macro_f1"]
                    - per_class(np.tensordot(weight, stack_b, axes=1))["macro_f1"])
    tail = (1 - confidence) / 2 * 100
    at_or_below = (np.sum(diffs <= 0) + 1) / (reps + 1)
    at_or_above = (np.sum(diffs >= 0) + 1) / (reps + 1)

    right_a = {k: a[k] == k[1] for k in a}
    right_b = {k: b[k] == k[1] for k in b}
    only_a = sum(1 for k in a if right_a[k] and not right_b[k])
    only_b = sum(1 for k in a if right_b[k] and not right_a[k])

    return {
        "cases": len(a),
        "subjects": len(subjects),
        "macro_f1_a": f1_a,
        "macro_f1_b": f1_b,
        "macro_f1_difference": f1_a - f1_b,
        "macro_f1_difference_ci95": [float(np.percentile(diffs, tail)),
                                     float(np.percentile(diffs, 100 - tail))],
        "p_bootstrap": float(min(1.0, 2 * min(at_or_below, at_or_above))),
        "accuracy_a": sum(right_a.values()) / len(a),
        "accuracy_b": sum(right_b.values()) / len(a),
        "a_right_b_wrong": only_a,
        "a_wrong_b_right": only_b,
        "p_mcnemar": mcnemar_exact(only_a, only_b),
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjustment across one family of comparisons."""
    order = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted
