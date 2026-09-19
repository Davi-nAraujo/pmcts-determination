"""Inverse-frequency weighted cross-entropy — Equation 2 of the manuscript.

    w_i = N / (C * n_i)

where N is the total sample count, C the number of classes and n_i the count of
class i. Weighting is either on (Equation 2) or off (plain cross-entropy); there
is no other setting. `6_kfold_cross_validation/weighting_ablation.py` measures
the two against each other.

A note on cross-framework comparability. Torch's `cross_entropy(reduction="mean")`
divides by `sum(w_yi)`, while Keras' `class_weight` divides by N. Equation 2 has
a count-weighted mean of exactly 1 — sum_i n_i * N / (C * n_i) = N — so
`sum(w_yi) ≈ N` over a batch and the two agree in expectation. The same weights
therefore mean the same loss scale, and the same effective learning rate, in the
YOLO, ViT and Keras arms of stage 2. `test_protocol.py` checks that identity.

A note on why this is a callback rather than a parameter: Ultralytics has no
class-weight argument. The criterion is swapped on the trainer at `on_train_start`,
after the device is known. That also means it CANNOT survive `model.tune()`,
which trains each iteration in a CLI subprocess — see
code/5_hyperparameter_optimization/tune_cv.py for the consequence.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


def equation_2(counts: list[int]) -> list[float]:
    """w_i = N / (C * n_i), for per-class counts in class-index order."""
    if any(c == 0 for c in counts):
        raise ValueError(f"Empty class would divide by zero: counts {counts}")
    total, n_classes = sum(counts), len(counts)
    return [total / (n_classes * c) for c in counts]


def class_weights(train_dir: Path) -> tuple[list[str], list[float]]:
    """Equation 2 weights from the image counts on disk.

    Returns (class_names, weights) with the class order matching the sorted
    directory order that the data loader will use.
    """
    class_dirs = sorted(d for d in train_dir.iterdir() if d.is_dir())
    if not class_dirs:
        raise ValueError(f"No class directories under {train_dir}")

    counts = [sum(1 for _ in d.glob("*")) for d in class_dirs]
    if any(c == 0 for c in counts):
        empty = [d.name for d, c in zip(class_dirs, counts) if c == 0]
        raise ValueError(f"Empty class directories would divide by zero: {empty}")

    return [d.name for d in class_dirs], equation_2(counts)


def register(model, train_dir: Path, verbose: bool = True):
    """Attach the Equation 2 criterion to a YOLO model before training.

    Must be called on the same in-process `YOLO` object that `.train()` is then
    called on. Re-attach after any `resume`, because the callback list does not
    survive reloading.
    """
    names, weights = class_weights(train_dir)

    def on_train_start(trainer):
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=trainer.device)
        if verbose:
            shown = {k: f"{v:.3f}" for k, v in zip(names, weights)}
            print(f"  class weights (Eq. 2): {shown}")

        class WeightedCriterion:
            def __call__(self, preds, batch):
                loss = F.cross_entropy(preds, batch["cls"], weight=weight_tensor)
                # Ultralytics expects (loss, detached loss for logging).
                return loss, loss.detach()

        trainer.model.criterion = WeightedCriterion()

    model.add_callback("on_train_start", on_train_start)
    return names, weights
