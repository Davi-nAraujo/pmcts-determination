"""Stage 7b — the held-out evaluation. THE ONLY READ OF THE TEST PARTITION.

Everything upstream — architecture, formulation, augmentation, hyperparameters —
was decided on the 117-subject pool, and the final models were trained with a
fixed budget before this runs. This scores the 23 test subjects, and nothing
downstream of it changes a model.

Reports both levels:
  * image level  — every projection scored independently;
  * case level   — Equation 1, softmax averaged over a region's 11 projections,
                   with a Wilson interval on accuracy and a subject-level
                   bootstrap interval on macro-F1.

Metrics are computed from `model.predict`, not `model.val()`: one pass gives
both levels, and the confusion matrix is built here with rows = true, so its
orientation does not depend on Ultralytics' internal (transposed, nc+1) layout.

    python code/7_final_training_and_evaluation/eval.py --seed 42

`--model` with `--split val|train` evaluates an arbitrary checkpoint for
debugging; its output goes to results/7_.../debug/ and must not be reported.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

from protocol import cv_harness as cv
from protocol import cv_run
from protocol import dataset as ds
from protocol import paths, runner, units

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "1_data_preprocessing"))

STAGE = 7


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=None,
                        help="evaluate the final model of this declared seed (a stage-7 unit)")
    parser.add_argument("--model", type=Path, default=None, help="any checkpoint (debugging)")
    parser.add_argument("--task", default=cv.QUATERNARY, choices=[cv.QUATERNARY, cv.BINARY])
    parser.add_argument("--split", default="test", choices=["test", "val", "train"],
                        help="anything but 'test' is for debugging and must not be reported")
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--device", default=0)
    args = parser.parse_args()

    if (args.seed is None) == (args.model is None):
        parser.error("pass exactly one of --seed or --model")

    stage_dir = paths.results(units.STAGE_DIRS[STAGE])
    if args.seed is not None:
        if args.split != "test":
            parser.error("--seed evaluates the test partition; use --model for other splits")
        name = units.seed_unit(args.seed)
        model_path = stage_dir / name / "final_model" / "final.pt"
        out_dir = stage_dir / name / "test_eval"
    else:
        model_path = args.model
        out_dir = stage_dir / "debug" / f"{args.model.parent.name}_{args.split}_eval"
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    class_names = ds.BINARY_CLASS_NAMES if args.task == cv.BINARY else ds.CLASS_NAMES

    if args.split == "test":
        print("=" * 70)
        print("READING THE HELD-OUT TEST PARTITION. Nothing after this may change")
        print("the model or the pipeline.")
        print("=" * 70)

    # Flatten the split into class directories the predictor can walk.
    from flatten_4class import flatten

    work = paths.work(f"eval_{out_dir.parent.name}_{args.split}_{args.task}")
    counts = flatten(paths.data(), split=args.split, dest=work, task=args.task,
                     link=True, force=True)
    print(f"\n{args.split}: {sum(counts.values())} images")

    records = runner.predict_split(model_path, work, class_names,
                                   imgsz=args.imgsz, device=args.device)
    cv_run.save_oof(out_dir / f"{args.split}_predictions.npz", records, class_names)

    image_summary = cv_run.image_level(records, class_names)
    case_summary = cv_run.case_level(records, class_names,
                                     seed=args.seed if args.seed is not None else None)

    # --- report -------------------------------------------------------------
    for label, summary in (("IMAGE LEVEL", image_summary), ("CASE LEVEL (Equation 1)", case_summary)):
        print(f"\n=== {label} ===")
        lo, hi = summary["accuracy_ci95"]
        print(f"  accuracy   {summary['correct']}/{summary['total']} = {summary['accuracy']:.4f}  "
              f"Wilson 95% CI [{lo:.4f}, {hi:.4f}]")
        print(f"  macro F1   {summary['macro_f1']:.4f}")
        for cls, stats in summary["per_class"].items():
            rlo, rhi = stats["recall_ci95"]
            print(f"    {cls:20s} P {stats['precision']:.4f}  R {stats['recall']:.4f} "
                  f"({stats['correct']}/{stats['support']})  [{rlo:.3f}, {rhi:.3f}]")
    lo, hi = case_summary["macro_f1_ci95"]
    print(f"\n  case macro-F1 95% CI (subject bootstrap) [{lo:.4f}, {hi:.4f}]")

    if case_summary["misclassified"]:
        print(f"\n  misclassified cases ({len(case_summary['misclassified'])}):")
        for m in case_summary["misclassified"]:
            print(f"    {m['subject']:12s} {m['true']} -> {m['predicted']}")

    payload = {
        "model": paths.portable(str(model_path)),
        "split": args.split,
        "task": args.task,
        "imgsz": args.imgsz,
        "image_level": image_summary,
        "case_level": case_summary,
        "class_names": class_names,
    }
    runner.write_json(out_dir / "metrics.json", payload)
    _plot_confusions(out_dir, np.array(image_summary["confusion"]),
                     np.array(case_summary["confusion"]), class_names)

    if args.seed is not None:
        units.write_unit(STAGE, units.seed_unit(args.seed), {
            "seed": args.seed,
            "delivered": args.seed == units.DELIVERED_SEED,
            "test_case_macro_f1": case_summary["macro_f1"],
            "test_case_macro_f1_ci95": case_summary["macro_f1_ci95"],
            "test_case_accuracy": case_summary["accuracy"],
            "test_case_accuracy_ci95": case_summary["accuracy_ci95"],
            "test_correct": case_summary["correct"],
            "test_total": case_summary["total"],
            "test_image_accuracy": image_summary["accuracy"],
            "test_image_macro_f1": image_summary["macro_f1"],
            "per_class_recall": {k: {"correct": v["correct"], "support": v["support"],
                                     "recall": v["recall"], "ci95": v["recall_ci95"]}
                                 for k, v in case_summary["per_class"].items()},
        }, {"final_train": "final_train.json", "test_eval": "test_eval/metrics.json"})

    shutil.rmtree(work, ignore_errors=True)
    print(f"\nwritten: {paths.portable(str(out_dir / 'metrics.json'))}")
    return 0


def _plot_confusions(out_dir: Path, image_conf, case_conf, class_names) -> None:
    """Confusion matrices, raw and row-normalised, rows = true."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    display = [c.replace("Cranio", "Skull").replace("Pelve", "Pelvis")
                .replace("_Feminino", " F").replace("_Feminina", " F")
                .replace("_Masculino", " M").replace("_Masculina", " M")
               for c in class_names]

    for name, conf in (("image", image_conf), ("case", case_conf)):
        for normalize in (False, True):
            data = np.asarray(conf, dtype=float)
            if normalize:
                rows = data.sum(axis=1, keepdims=True)
                data = np.divide(data, rows, out=np.zeros_like(data), where=rows > 0)

            fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=200)
            im = ax.imshow(data, cmap="Blues", vmin=0, vmax=data.max() or 1)
            ax.set_xticks(range(len(display)), display, rotation=45, ha="right")
            ax.set_yticks(range(len(display)), display)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{name} level" + (" (normalised)" if normalize else ""))
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    text = f"{data[i, j]:.2f}" if normalize else f"{int(data[i, j])}"
                    ax.text(j, i, text, ha="center", va="center",
                            color="white" if data[i, j] > data.max() * 0.6 else "black", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
            fig.tight_layout()
            suffix = "_normalized" if normalize else ""
            fig.savefig(out_dir / f"confusion_{name}{suffix}.png")
            plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
