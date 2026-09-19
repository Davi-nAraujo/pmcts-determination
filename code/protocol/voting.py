"""Case-level fusion — Equation 1 of the manuscript.

    y_subject = argmax_c ( (1/K) * sum_k p_k(c) ),    K = 11

Each anatomical region of each subject is imaged as K angular projections. The
softmax vectors of those projections are averaged and the argmax taken, so a
confident view outweighs an ambiguous one. This is probability-level fusion, not
majority voting over predicted labels — the distinction matters, because
averaging labels discards exactly the confidence that makes the fusion work.

A case is one (true class, subject) pair: a subject contributes up to two cases,
one per region. 140 subjects with 136 paired and 4 single-region give 276 cases
in the pool + test, of which the test partition holds 46.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def aggregate_cases(records) -> dict[tuple[int, str], np.ndarray]:
    """Group per-image probability vectors into cases.

    `records` is an iterable of (true_class_index, subject_id, probs), where
    probs is the softmax vector for one image. Returns the mean probability
    vector per case.
    """
    collected: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
    for true_idx, subject_id, probs in records:
        collected[(int(true_idx), subject_id)].append(np.asarray(probs, dtype=np.float64))
    return {key: np.mean(vectors, axis=0) for key, vectors in collected.items()}


def case_confusion(case_means: dict[tuple[int, str], np.ndarray], n_classes: int) -> np.ndarray:
    """Confusion matrix over cases, rows = true, columns = predicted."""
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for (true_idx, _subject), mean_probs in case_means.items():
        matrix[true_idx, int(np.argmax(mean_probs))] += 1
    return matrix


def case_predictions(case_means: dict[tuple[int, str], np.ndarray]):
    """Yield (subject_id, true_index, predicted_index) per case, sorted.

    Used to list the misclassified subjects by name.
    """
    for (true_idx, subject_id), mean_probs in sorted(case_means.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        yield subject_id, true_idx, int(np.argmax(mean_probs))


def vote_subset(case_records: dict[tuple[int, str], list[np.ndarray]], k: int, rng) -> np.ndarray | None:
    """Average a random subset of k projections for one case.

    Returns None when the case has fewer than k projections, so the caller can
    exclude it and report how many cases actually contributed.

    Measured out of fold rather than on the test split: there, every case has
    exactly 11 projections, so a K=11 row samples nothing and its standard
    deviation is structurally zero rather than small.
    """
    if len(case_records) < k:
        return None
    idx = rng.choice(len(case_records), size=k, replace=False)
    return np.mean([case_records[i] for i in idx], axis=0)
