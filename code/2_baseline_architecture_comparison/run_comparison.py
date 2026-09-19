"""Stage 2 — the seven-architecture benchmark (Table 2), scored by cross-validation.

    ConvNeXt-Tiny · EfficientNetV2-B0 · ResNet50 · VGG16 · ViT-B/16 · YOLO11n · YOLO26n

**This stage benchmarks; it does not select.** YOLO26n is carried into stages 3-7
by a declaration made before any run, for deployment efficiency (~1.5 M
parameters against ~24 M for ResNet50 and ~86 M for ViT-B/16) — see
docs/METHODOLOGY.md. Table 2 ranks all seven by out-of-fold case-level macro-F1
with 95% intervals and parameter counts, and whatever that ranking shows is
reported as it is. `protocol/aggregate.py` tests each arm against YOLO26n on the
same out-of-fold cases.

Every arm shares:

    ImageNet-pretrained backbone, fine-tuned end to end
    224 px input, up to 300 epochs, early stopping at patience 100
    Equation 2 class weighting, one seed for everything
    scored out of fold on the 117-subject pool; the test partition is not read

The rest — optimizer, online augmentation, input geometry, early-stopping
monitor, batch size and head — is each framework's standard recipe
(docs/METHODOLOGY.md) and is recorded in every unit.

Each architecture is one unit of work (protocol/units.py): it runs all five
folds on one machine and writes results/2_baseline_architecture_comparison/<arch>/.
The Keras arms run in the iml-tf environment as subprocesses; the torch arms run
here. Table 2 is built afterwards from all units by `protocol/aggregate.py`.

    python code/2_baseline_architecture_comparison/run_comparison.py --arch resnet50
    python code/2_baseline_architecture_comparison/run_comparison.py --all
    python code/2_baseline_architecture_comparison/run_comparison.py --arch yolo26n --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from protocol import cv_harness as cv
from protocol import cv_run, paths, runner, units

HERE = Path(__file__).resolve().parent
STAGE = 2

KERAS_ARCHS = ["vgg16", "resnet50", "convnext_tiny", "efficientnetv2b0"]
TORCH_ARCHS = ["vitb16"]
# ImageNet-pretrained classification checkpoints, like every other arm.
YOLO_ARCHS = {
    "yolo11n": "yolo11n-cls.pt",
    "yolo26n": "yolo26n-cls.pt",
}
ALL_ARCHS = KERAS_ARCHS + TORCH_ARCHS + list(YOLO_ARCHS)
assert sorted(ALL_ARCHS) == sorted(units.ARCHITECTURES)

IMGSZ = 224
EPOCHS = 300
PATIENCE = 100
YOLO_BATCH = 64


def run_keras_or_torch(arch: str, fold_root: Path, out_dir: Path, task: str,
                       epochs: int, patience: int, seed: int) -> None:
    """Train one non-YOLO arm as a subprocess in the right environment."""
    if arch in KERAS_ARCHS:
        interpreter = os.environ.get("IML_PYTHON_TF")
        if not interpreter:
            raise SystemExit("IML_PYTHON_TF is not set; source ./env.sh")
        script, extra = HERE / "train_keras.py", ["--arch", arch]
    else:
        interpreter = os.environ.get("IML_PYTHON", sys.executable)
        script, extra = HERE / "train_vit.py", []

    cmd = [
        interpreter, str(script),
        "--train-dir", str(fold_root / "train"),
        "--val-dir", str(fold_root / "val"),
        "--out", str(out_dir),
        "--task", task,
        "--epochs", str(epochs),
        "--patience", str(patience),
        "--seed", str(seed),
        *extra,
    ]
    env = paths.tensorflow_env(interpreter) if arch in KERAS_ARCHS else dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parent)
    with open(out_dir / "train.log", "w", encoding="utf-8") as log:
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        tail = (out_dir / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        raise SystemExit(f"{arch} failed with exit code {result.returncode}:\n" + "\n".join(tail))


def pool_oof(files: list[Path]) -> tuple[list, list[str]]:
    """Concatenate per-fold out-of-fold predictions into one pooled set."""
    records, class_names = [], None
    for path in files:
        data = np.load(path, allow_pickle=True)
        class_names = [str(c) for c in data["class_names"]]
        records.extend(
            (int(t), str(s), p)
            for t, s, p in zip(data["true_idx"], data["subject"], data["probs"])
        )
    return records, class_names


def yolo_parameters(weights: Path) -> int:
    from ultralytics import YOLO

    runner.configure_ultralytics()
    return int(sum(p.numel() for p in YOLO(str(weights)).model.parameters()))


def evaluate_arch(arch: str, args, folds) -> dict:
    """Train one architecture across the folds and write its unit."""
    unit = units.begin_unit(STAGE, arch, uses_tensorflow=arch in KERAS_ARCHS)
    print(f"\n{'=' * 60}\n{arch}\n{'=' * 60}")

    if arch in YOLO_ARCHS:
        config = runner.TrainConfig(
            model=YOLO_ARCHS[arch], epochs=args.epochs, batch=YOLO_BATCH,
            imgsz=IMGSZ, patience=args.patience, seed=args.seed, hyp=runner.load_hyp(),
        )
        result = cv_run.run_cv(config, unit, task=args.task, folds=folds,
                               resume=not args.no_resume)
        summary = result.summary()
        records, class_names = result.oof_records, result.class_names
        parameters = yolo_parameters(runner.resolve_weights(unit / folds[0].name / "weights"))
        training = {"framework": "ultralytics", **config.summary()}
        folds_detail = summary["folds"]
    else:
        oof_files, folds_detail = [], []
        for fold in folds:
            fold_dir = unit / fold.name
            fold_dir.mkdir(parents=True, exist_ok=True)
            marker = next(fold_dir.glob("oof_*.npz"), None)
            if marker and not args.no_resume:
                print(f"  {fold.name}: reusing existing predictions")
            else:
                print(f"  {fold.name}: training")
                fold_root = cv.materialize(fold, paths.work(f"arch/{arch}"), task=args.task)
                run_keras_or_torch(arch, fold_root, fold_dir, args.task, args.epochs,
                                   args.patience, args.seed)
                cv.cleanup(fold)
            oof_files.append(next(fold_dir.glob("oof_*.npz")))
            fold_metrics = json.loads(next(fold_dir.glob("metrics_*.json")).read_text(encoding="utf-8"))
            folds_detail.append({"fold": fold.index, **{k: v for k, v in fold_metrics.items()
                                                        if k not in ("image_level", "confusion")}})
        records, class_names = pool_oof(oof_files)
        cv_run.save_oof(unit / "oof_predictions.npz", records, class_names)
        parameters = folds_detail[0]["parameters"]
        training = {"framework": "keras" if arch in KERAS_ARCHS else "timm",
                    **{k: folds_detail[0].get(k) for k in (
                        "optimizer", "learning_rate", "batch", "backbone", "pretrained_weights",
                        "preprocess_input", "normalisation", "weight_decay", "weighted", "patience")
                       if k in folds_detail[0]},
                    "epochs": args.epochs, "imgsz": IMGSZ, "seed": args.seed}

    cases = cv_run.case_level(records, class_names, seed=args.seed)
    images = cv_run.image_level(records, class_names)

    row = {
        "arch": arch,
        "predeclared": arch == units.PREDECLARED_ARCHITECTURE,
        "parameters": parameters,
        "folds_run": [f.index for f in folds],
        "oof_case_macro_f1": cases["macro_f1"],
        "oof_case_macro_f1_ci95": cases["macro_f1_ci95"],
        "oof_case_accuracy": cases["accuracy"],
        "oof_case_accuracy_ci95": cases["accuracy_ci95"],
        "oof_correct": cases["correct"],
        "oof_total": cases["total"],
        "oof_image_accuracy": images["accuracy"],
        "oof_image_macro_f1": images["macro_f1"],
        "per_class_recall": {k: v["recall"] for k, v in cases["per_class"].items()},
    }
    units.write_unit(STAGE, arch, row, {"training": training, "folds": folds_detail,
                                        "case_level": cases, "image_level": images})
    print(f"  -> out-of-fold cases: macro-F1 {cases['macro_f1']:.4f} "
          f"[{cases['macro_f1_ci95'][0]:.3f}, {cases['macro_f1_ci95'][1]:.3f}], "
          f"accuracy {cases['correct']}/{cases['total']} = {cases['accuracy']:.4f}, "
          f"{parameters / 1e6:.2f} M parameters")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", nargs="+", choices=ALL_ARCHS, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--task", default=cv.QUATERNARY, choices=[cv.QUATERNARY, cv.BINARY])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=paths.seed())
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="run only these folds (smoke and determinism checks; not reportable)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2 epochs, for wiring checks only")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 2
    selected = ALL_ARCHS if args.all else (args.arch or [])
    if not selected:
        parser.error("pass --all or --arch <name> [...]")

    folds = cv.make_folds()
    cv.verify_no_test_leakage(folds=folds)
    if args.folds:
        folds = [f for f in folds if f.index in args.folds]
    print(f"{len(folds)} fold(s); test partition not read by this stage.")

    for arch in selected:
        evaluate_arch(arch, args, folds)

    print("\nTable 2 is built from every finished unit, on any machine, by:")
    print("    python code/protocol/aggregate.py --stage 2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
