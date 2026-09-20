"""Train and score one fold with an Ultralytics classification model.

Every stage that trains a YOLO model goes through here, so that the optimizer is
always named, the weighted loss is always attached in-process, the seed is
always passed, weights are always read from `models/`, and out-of-fold
predictions always come back in the same shape.

Ultralytics behaviours this module neutralises (verified in 8.4.32):

  * **`optimizer='auto'` discards `lr0` and `momentum`.** `engine/trainer.py:976`
    logs it plainly, then picks `("MuSGD", 0.01)` when the run exceeds 10,000
    iterations and `("AdamW", 0.002*5/(4+nc))` otherwise — 0.00125 at nc=4. A
    short cross-validation fold and a long final retrain would therefore run
    different optimizers at different rates. `optimizer` is always named here.

  * **`warmup_bias_lr` is forced to 0.0 only on the auto path.** Naming the
    optimizer skips that line and restores the 0.1 default, giving bias
    parameters a warmup rate far above lr0. It is therefore pinned explicitly in
    the baseline hyperparameters.

  * **The default seed is 0**, independent of anything else in the study, so
    `seed` is passed on every call.

  * **Bare weight names download into the working directory.** `YOLO("x.pt")`
    fetches from GitHub when `x.pt` is not found, and the AMP check loads
    `yolo26n.pt` the same way. Checkpoints are resolved through
    `protocol.paths.model`, and Ultralytics' own weights directory is pointed at
    `models/`, so nothing is fetched at runtime.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import re
import shutil
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from protocol import dataset as ds
from protocol import paths, weighted_loss

# Ultralytics' classification fitness is (top1 + top5) / 2, and top5 is
# identically 1.0 for four classes, so fitness = 0.5 + top1/2 and can never fall
# below 0.5. Anything that ranks configurations should use top1 directly.
FITNESS_FLOOR_4CLASS = 0.5

# The font Ultralytics draws plot labels with. It fetches it on first use when it
# is not in its config directory, so it ships in models/ with the weights.
ULTRALYTICS_FONT = "Arial.ttf"


@dataclass
class TrainConfig:
    """Everything that defines one training run."""

    model: str = "yolo26n-cls.pt"        # ImageNet-pretrained classification checkpoint,
                                          # or an architecture YAML to build from scratch
    pretrained: str | None = None         # extra weights transferred into a YAML-built model
    epochs: int = 100
    batch: int = 64
    imgsz: int = 448
    optimizer: str = "AdamW"              # never "auto" — see the module docstring
    patience: int = 0                     # 0 = no early stopping; run the full budget
    workers: int = 4
    device: int | str = 0
    weighted: bool = True                 # Equation 2 on, or plain cross-entropy
    seed: int = field(default_factory=paths.seed)
    hyp: dict = field(default_factory=dict)

    def summary(self) -> dict:
        d = asdict(self)
        d["hyp"] = dict(self.hyp)
        return d


def configure_ultralytics() -> None:
    """Make Ultralytics read weights from models/ and never phone home.

    `env.sh` points YOLO_CONFIG_DIR at a directory inside this checkout, so each
    machine starts from Ultralytics' defaults rather than from whatever its
    user-level settings file holds. This then points the weights directory at
    models/ (where the AMP check finds `yolo26n.pt`), turns usage analytics off,
    and supplies the plotting font from models/. Idempotent.
    """
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics.utils import SETTINGS, USER_CONFIG_DIR

    wanted = {"weights_dir": str(paths.models()), "sync": False}
    if any(SETTINGS.get(k) != v for k, v in wanted.items()):
        SETTINGS.update(wanted)

    font = paths.models() / ULTRALYTICS_FONT
    target = Path(USER_CONFIG_DIR) / ULTRALYTICS_FONT
    if font.exists() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(font, target)


def load_model(config: TrainConfig):
    """Build the YOLO model for a run from local files only."""
    configure_ultralytics()
    from ultralytics import YOLO

    # An architecture YAML ships inside the package; a checkpoint must be in models/.
    source = config.model if config.model.endswith(".yaml") else str(paths.model(config.model))
    model = YOLO(source)
    if config.pretrained:
        model = model.load(str(paths.model(config.pretrained)))
    return model


def load_hyp(path: Path | None = None) -> dict:
    """Load a hyperparameter YAML.

    Defaults to the baseline shipped beside this module, which is what stages 2-4
    use — they run before the tuner exists. Stage 6 passes stage 5's output.
    """
    path = path or Path(__file__).parent / "baseline_hyp.yaml"
    with open(path, encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    return {k: v for k, v in loaded.items() if not k.startswith("_")}


def train_fold(config: TrainConfig, fold_root: Path, project: Path, name: str,
               log_path: Path | None = None) -> Path:
    """Train one fold. Returns the directory holding its weights.

    `fold_root` is a materialised fold tree with train/ and val/ subdirectories.
    `project` is passed absolute so Ultralytics does not prepend runs/classify/.

    `log_path` captures the trainer's console output, which is the only place
    the *effective* optimizer is stated: Ultralytics logs
    `optimizer: AdamW(lr=..., momentum=...)` from `build_optimizer`, after the
    auto-override has or has not happened. `args.yaml` records what was passed,
    not what was used, so it cannot answer that question.
    """
    model = load_model(config)

    if config.weighted:
        weighted_loss.register(model, fold_root / "train")

    if log_path:
        # Ultralytics emits through its own `LOGGER`, whose handler is bound to
        # the real stdout at import time, so redirect_stdout does not capture it
        # — and the optimizer line we most need lives there. Attach a handler.
        with _capture_ultralytics_log(log_path):
            _train_call(model, config, fold_root, project, name)
    else:
        _train_call(model, config, fold_root, project, name)

    run_dir = Path(project) / name
    _release(model)
    return run_dir / "weights"


@contextlib.contextmanager
def _capture_ultralytics_log(log_path: Path):
    """Tee Ultralytics' logger to a file for the duration of a training run.

    Everything the trainer states about what it actually did — the built
    optimizer and its learning rate above all — goes through this logger. Also
    captures stdout, so `print` output from our own callbacks (the class-weight
    line) lands in the same file.
    """
    import logging

    from ultralytics.utils import LOGGER

    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(handler)

    class _Tee:
        """Minimal stdout stand-in that writes to a file."""

        encoding = "utf-8"
        errors = "replace"

        def __init__(self, fh):
            self.fh = fh

        def write(self, text):
            self.fh.write(text)
            return len(text)

        def flush(self):
            self.fh.flush()

        def isatty(self):
            return False

    try:
        with open(log_path.with_suffix(".stdout"), "w", encoding="utf-8") as fh:
            with contextlib.redirect_stdout(_Tee(fh)):
                yield
    finally:
        handler.flush()
        LOGGER.removeHandler(handler)
        handler.close()
        # Fold the captured stdout into the main log so callers read one file.
        stdout_path = log_path.with_suffix(".stdout")
        if stdout_path.exists():
            with open(log_path, "a", encoding="utf-8") as out:
                out.write(stdout_path.read_text(encoding="utf-8", errors="replace"))
            stdout_path.unlink()


def _train_call(model, config: TrainConfig, fold_root: Path, project: Path, name: str):
    return model.train(
        data=str(fold_root.absolute()),
        epochs=config.epochs,
        patience=config.patience,
        batch=config.batch,
        imgsz=config.imgsz,
        optimizer=config.optimizer,
        seed=config.seed,
        deterministic=True,
        project=str(Path(project).absolute()),
        name=name,
        exist_ok=True,
        device=config.device,
        workers=config.workers,
        **config.hyp,
    )


ANSI = re.compile(r"\x1b\[[0-9;]*m")

OPTIMIZER_LINE = re.compile(
    r"optimizer:\s*(?P<name>[A-Za-z]+)\((?:lr=(?P<lr>[0-9.eE+-]+))?(?:,\s*momentum=(?P<momentum>[0-9.eE+-]+))?"
)


def parse_optimizer(log_text: str) -> dict | None:
    """Recover the optimizer Ultralytics actually built, from its own log line.

    `args.yaml` shows what was passed, whereas this line is emitted by
    `build_optimizer` after the auto path has had its chance to replace the
    values — so it is the authoritative record of what trained the model.
    """
    # Ultralytics colours its log lines, so `optimizer:` and the value are
    # separated by an ANSI reset sequence.
    match = OPTIMIZER_LINE.search(ANSI.sub("", log_text))
    if not match:
        return None
    return {
        "optimizer": match.group("name"),
        "lr": float(match.group("lr")) if match.group("lr") else None,
        "momentum": float(match.group("momentum")) if match.group("momentum") else None,
    }


def resolve_weights(weights_dir: Path, prefer: str = "best") -> Path:
    """Pick a checkpoint, with an explicit preference.

    `prefer="last"` matters: scoring a fold with `best.pt` scores it at the
    epoch chosen by peak accuracy on the very split it is then scored against,
    which biases the fold estimate upward. Stage 6 reports both, which is why
    this is a parameter and not a constant.
    """
    primary = weights_dir / f"{prefer}.pt"
    if primary.exists():
        return primary
    fallback = weights_dir / ("last.pt" if prefer == "best" else "best.pt")
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"No checkpoint in {weights_dir}")


def predict_split(weights: Path, split_dir: Path, class_names: list[str],
                  imgsz: int = 448, device: int | str = 0):
    """Predict every image in a class-directory tree.

    Yields (true_index, subject_id, probs) — the shape `protocol.voting` consumes.
    Predicting rather than validating is what makes out-of-fold fusion possible:
    `model.val()` returns aggregate metrics and throws the per-image vectors away.
    """
    configure_ultralytics()
    from ultralytics import YOLO

    model = YOLO(str(weights))
    records = []
    for true_idx, cls in enumerate(class_names):
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        images = sorted(p for p in cls_dir.iterdir() if p.is_file())
        if not images:
            continue
        results = model.predict(
            source=[str(p) for p in images], imgsz=imgsz, device=device, verbose=False
        )
        for image, result in zip(images, results):
            records.append((true_idx, ds.case_id(image.name), result.probs.data.cpu().numpy()))
    _release(model)
    return records


def epoch_summary(results_csv: Path) -> dict:
    """Read a fold's per-epoch trace.

    Returns the peak-Top-1 epoch and the final-epoch value, because the gap
    between them is the optimism of best-epoch scoring. Also reports the
    effective initial learning rate recovered from the annealed trace, which is
    how a reader can check that the named optimizer actually took effect.
    """
    import csv

    with open(results_csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}

    def col(row, *candidates):
        for c in candidates:
            for key in row:
                if key.strip() == c:
                    return float(row[key])
        return float("nan")

    top1 = [col(r, "metrics/accuracy_top1") for r in rows]
    lrs = [col(r, "lr/pg0") for r in rows]
    n = len(rows)
    best_idx = int(np.nanargmax(top1))

    # Recover the initial learning rate by inverting the linear schedule. Only
    # valid once the run has left warmup: during warmup Ultralytics interpolates
    # the rate up from zero, so the recorded value is not schedule * lr0 and the
    # inversion reads far too low. A 2-epoch probe under warmup_epochs=3 looks
    # exactly like an optimizer override if this guard is missing.
    #
    # The schedule runs over the epoch budget that was *requested*, not over the
    # epochs that were actually run: `_setup_scheduler` closes over `self.epochs`
    # and early stopping cuts the trace short without rescaling it. Inverting
    # with the length of the trace therefore divides by far too small a factor
    # and overstates lr0 — by 21x on a 128/300 fold, which is exactly the shape
    # of an optimizer override. The declared budget comes from args.yaml.
    lrf, warmup_epochs, scheduled_epochs = None, None, None
    args_yaml = results_csv.parent / "args.yaml"
    if args_yaml.exists():
        with open(args_yaml, encoding="utf-8") as fh:
            written = yaml.safe_load(fh) or {}
        lrf = written.get("lrf")
        warmup_epochs = written.get("warmup_epochs")
        scheduled_epochs = written.get("epochs")
    lrf = 0.0199 if lrf is None else float(lrf)
    warmup_epochs = 0.0 if warmup_epochs is None else float(warmup_epochs)
    # Without args.yaml the budget is unknowable; assume the trace ran to the end,
    # which is the only case where the two lengths agree.
    scheduled_epochs = n if scheduled_epochs is None else int(scheduled_epochs)

    past_warmup = n > warmup_epochs + 1
    effective_lr0 = float("nan")
    if n > 1 and past_warmup and not np.isnan(lrs[-1]):
        factor = max(1 - (n - 1) / scheduled_epochs, 0.0) * (1 - lrf) + lrf
        effective_lr0 = lrs[-1] / factor if factor else float("nan")

    return {
        "total_epochs": n,
        "scheduled_epochs": scheduled_epochs,
        "lrf": lrf,
        "warmup_epochs": warmup_epochs,
        "lr0_recoverable": bool(past_warmup),
        "best_epoch_top1": best_idx + 1,
        "best_top1": top1[best_idx],
        "last_top1": top1[-1],
        "best_minus_last": top1[best_idx] - top1[-1],
        "epochs_within_1pp": int(sum(1 for t in top1 if t >= top1[best_idx] - 0.01)),
        "nan_val_loss_epochs": [i + 1 for i, r in enumerate(rows)
                                if np.isnan(col(r, "val/loss"))],
        "final_lr": lrs[-1] if lrs else float("nan"),
        "effective_lr0": effective_lr0,
    }


def _release(model) -> None:
    """Free the model and the CUDA cache between folds.

    Five folds in one process otherwise accumulate allocator fragmentation and
    dataloader file handles until the sixth run fails on a 12 GB card.
    """
    try:
        del model
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_json(path: Path, payload: dict) -> None:
    """Write a result file with every machine path rendered portable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    path.write_text(paths.portable(text), encoding="utf-8")


def make_portable(path: Path) -> None:
    """Rewrite a text artifact in place with machine paths replaced (args.yaml)."""
    if path.exists():
        path.write_text(paths.portable(path.read_text(encoding="utf-8")), encoding="utf-8")
