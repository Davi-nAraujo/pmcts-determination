"""Shared protocol for the pipeline.

Everything that defines *how* the study measures things lives here, so that no
stage can quietly measure differently from another:

    paths              where things live, resolved from env.sh
    dataset            corpus conventions: classes, regions, subject IDs
    cv_harness         subject-level stratified folds; the measuring instrument
    cv_run             one configuration across all folds, out-of-fold predictions
    runner             one Ultralytics training run: named optimizer, seed, local weights
    weighted_loss      Equation 2, inverse-frequency class weights (on or off)
    voting             Equation 1, softmax averaging over projections
    metrics            Wilson and Student-t intervals, per-class metrics
    determinism        seeds and deterministic kernels for torch and TensorFlow
    fingerprint        environment, data and weight fingerprints stored with results
    aggregate          builds each stage's table from its committed result units
    check_environment  compares this machine against envs/reference_fingerprint.json

Import as `from protocol import cv_harness`; `code/` is on PYTHONPATH via env.sh.
"""

__all__ = [
    "paths", "dataset", "cv_harness", "cv_run", "runner", "weighted_loss", "voting",
    "metrics", "determinism", "fingerprint", "aggregate",
]
