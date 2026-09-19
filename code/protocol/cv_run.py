"""Run one configuration across all folds and collect out-of-fold predictions.

This is the function stages 2, 3, 5 and 6 all call. Because they share it, a
configuration compared in stage 3 is measured exactly the way the configuration
reported in stage 6 is, and none of them can reach the test partition.

What comes back, per configuration:

  * **best-epoch and last-epoch Top-1 for every fold.** Both, always. Scoring a
    fold with `best.pt` means scoring it at the epoch chosen by peak accuracy on
    the very split being scored — a maximum over epochs on the evaluation data,
    which is optimistic. The fixed-endpoint number is not; the gap between the
    two is reported.
  * **Pooled out-of-fold predictions.** Every pool subject is predicted exactly
    once, by the fold model that did not train on it. This is what makes the
    stage-4 decision matrix legitimate and what lets the soft-voting sweep be
    measured on ~230 cases instead of 46.

Configurations are compared on the pooled out-of-fold **case-level macro-F1**:
one number over all subjects rather than a mean of five noisy ones, computed on
the Equation 1 case predictions, and insensitive to the class imbalance that
accuracy rewards.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from protocol import cv_harness as cv
from protocol import dataset as ds
from protocol import metrics, paths, runner, voting

# Written into a fold directory only once its training has returned. Ultralytics
# writes results.csv and last.pt every epoch, so their presence alone would make
# an interrupted fold look finished.
FOLD_DONE = "fold_done.json"


@dataclass
class FoldResult:
    index: int
    best_top1: float
    last_top1: float
    best_epoch: int
    total_epochs: int
    effective_lr0: float
    optimizer_built: dict | None = None
    nan_val_loss_epochs: list = field(default_factory=list)
    val_subjects: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "fold": self.index,
            "best_top1": self.best_top1,
            "last_top1": self.last_top1,
            "best_minus_last": self.best_top1 - self.last_top1,
            "best_epoch": self.best_epoch,
            "total_epochs": self.total_epochs,
            "effective_lr0": self.effective_lr0,
            "optimizer_built": self.optimizer_built,
            "nan_val_loss_epochs": self.nan_val_loss_epochs,
            "val_subjects": self.val_subjects,
            "seconds": round(self.seconds, 1),
        }


def case_level(records, class_names: list[str], seed: int | None = None) -> dict:
    """Equation 1 case metrics for a pooled prediction set, with intervals."""
    case_means = voting.aggregate_cases(records)
    confusion = voting.case_confusion(case_means, len(class_names))
    summary = metrics.summarize(confusion, class_names)
    predictions = list(voting.case_predictions(case_means))
    summary["macro_f1_ci95"] = list(metrics.bootstrap_macro_f1(
        predictions, len(class_names), seed=paths.seed() if seed is None else seed))
    summary["confusion"] = confusion.tolist()
    summary["misclassified"] = [
        {"subject": s, "true": class_names[t], "predicted": class_names[p]}
        for s, t, p in predictions if t != p
    ]
    return summary


def image_level(records, class_names: list[str]) -> dict:
    n = len(class_names)
    confusion = np.zeros((n, n), dtype=int)
    for true_idx, _subject, probs in records:
        confusion[true_idx, int(np.argmax(probs))] += 1
    summary = metrics.summarize(confusion, class_names)
    summary["confusion"] = confusion.tolist()
    return summary


def save_oof(path: Path, records, class_names: list[str]) -> None:
    np.savez_compressed(
        path,
        true_idx=np.array([r[0] for r in records], dtype=np.int16),
        subject=np.array([r[1] for r in records], dtype=object),
        probs=np.stack([r[2] for r in records]),
        class_names=np.array(class_names, dtype=object),
    )


@dataclass
class CVResult:
    run_name: str
    task: str
    config: dict
    folds: list[FoldResult]
    oof_records: list          # (true_idx, subject_id, probs) pooled across folds
    class_names: list[str]

    def fold_mean(self, which: str = "best") -> tuple[float, float, float, float]:
        values = [getattr(f, f"{which}_top1") for f in self.folds]
        mean, low, high = metrics.t_interval(values)
        return mean, metrics.sample_sd(values), low, high

    def summary(self) -> dict:
        best_mean, best_sd, best_lo, best_hi = self.fold_mean("best")
        last_mean, last_sd, last_lo, last_hi = self.fold_mean("last")
        cases = case_level(self.oof_records, self.class_names)
        images = image_level(self.oof_records, self.class_names)
        return {
            "run_name": self.run_name,
            "task": self.task,
            "config": self.config,
            "folds": [f.to_dict() for f in self.folds],
            "fold_mean_best_epoch": {
                "mean": best_mean, "sd_ddof1": best_sd, "ci95": [best_lo, best_hi],
            },
            "fold_mean_fixed_endpoint": {
                "mean": last_mean, "sd_ddof1": last_sd, "ci95": [last_lo, last_hi],
            },
            "best_epoch_optimism_pp": (best_mean - last_mean) * 100,
            "out_of_fold_case_level": cases,
            "out_of_fold_image_level": images,
            # The single figure configurations are compared on.
            "selection_metric": cases["macro_f1"],
            "selection_metric_name": "out-of-fold case-level macro-F1",
        }


def run_cv(
    config: runner.TrainConfig,
    out_dir: Path,
    task: str = cv.QUATERNARY,
    folds: list[cv.Fold] | None = None,
    keep_weights: bool = False,
    resume: bool = True,
    verbose: bool = True,
    prepare=None,
) -> CVResult:
    """Train `config` on every fold and pool the out-of-fold predictions.

    `out_dir` holds one subdirectory per fold and the pooled
    `oof_predictions.npz`. `resume` skips folds whose training finished, so an
    interrupted run costs at most the fold in progress.

    `prepare(fold, work, task) -> Path` builds the tree a fold trains on when
    that is more than the plain fold (stage 3's offline augmentation). Its val/
    split must be the plain held-out fold; a reused fold therefore skips it and
    predicts from the plain tree.
    """
    folds = folds or cv.make_folds()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = paths.work(f"cv/{out_dir.parent.name}/{out_dir.name}")
    class_names = ds.BINARY_CLASS_NAMES if task == cv.BINARY else ds.CLASS_NAMES

    fold_results: list[FoldResult] = []
    oof_records: list = []

    for fold in folds:
        started = time.time()
        run_dir = out_dir / fold.name
        weights_dir = run_dir / "weights"
        log_path = out_dir / f"{fold.name}.log"

        if resume and (run_dir / FOLD_DONE).exists():
            if verbose:
                print(f"  {fold.name}: reusing finished run")
            fold_root = cv.materialize(fold, work, task=task)
        else:
            if verbose:
                print(f"  {fold.name}: training ({len(fold.train_subjects)} train / "
                      f"{len(fold.val_subjects)} val subjects)")
            fold_root = (prepare(fold, work, task) if prepare
                         else cv.materialize(fold, work, task=task))
            weights_dir = runner.train_fold(config, fold_root, project=out_dir,
                                            name=fold.name, log_path=log_path)
            runner.make_portable(run_dir / "args.yaml")
            built = (runner.parse_optimizer(log_path.read_text(encoding="utf-8", errors="replace"))
                     if log_path.exists() else None)
            runner.write_json(run_dir / FOLD_DONE, {"optimizer_built": built,
                                                    "seconds": round(time.time() - started, 1)})

        done = json.loads((run_dir / FOLD_DONE).read_text(encoding="utf-8"))
        trace = runner.epoch_summary(run_dir / "results.csv")

        # Out-of-fold predictions come from best.pt, matching how the fold's
        # headline accuracy is computed; the fixed-endpoint number is read from
        # the trace rather than re-predicted, so this costs one pass, not two.
        weights = runner.resolve_weights(weights_dir, prefer="best")
        records = runner.predict_split(
            weights, fold_root / "val", class_names, imgsz=config.imgsz, device=config.device
        )
        oof_records.extend(records)

        fold_results.append(
            FoldResult(
                index=fold.index,
                best_top1=trace.get("best_top1", float("nan")),
                last_top1=trace.get("last_top1", float("nan")),
                best_epoch=trace.get("best_epoch_top1", -1),
                total_epochs=trace.get("total_epochs", -1),
                effective_lr0=trace.get("effective_lr0", float("nan")),
                optimizer_built=done.get("optimizer_built"),
                nan_val_loss_epochs=trace.get("nan_val_loss_epochs", []),
                val_subjects=len(fold.val_subjects),
                seconds=time.time() - started,
            )
        )

        cv.cleanup(fold)
        if fold_root.exists() and fold_root != fold.root:
            shutil.rmtree(fold_root, ignore_errors=True)
        if not keep_weights:
            for leftover in weights_dir.glob("*.pt"):
                if leftover.name not in ("best.pt", "last.pt"):
                    leftover.unlink()

        if verbose:
            r = fold_results[-1]
            print(f"    best {r.best_top1:.4f} | last {r.last_top1:.4f} "
                  f"| epoch {r.best_epoch}/{r.total_epochs} | {r.seconds:.0f}s")

    result = CVResult(
        run_name=out_dir.name, task=task, config=config.summary(),
        folds=fold_results, oof_records=oof_records, class_names=class_names,
    )
    save_oof(out_dir / "oof_predictions.npz", oof_records, class_names)
    shutil.rmtree(work, ignore_errors=True)
    return result


def load_oof(path: Path) -> tuple[list, list[str]]:
    """Read a saved out-of-fold prediction set back.

    Lets stage 4 build its decision matrix without retraining anything, and lets
    the voting sensitivity sweep run from stored predictions.
    """
    data = np.load(path, allow_pickle=True)
    class_names = [str(c) for c in data["class_names"]]
    records = [
        (int(t), str(s), p)
        for t, s, p in zip(data["true_idx"], data["subject"], data["probs"])
    ]
    return records, class_names
