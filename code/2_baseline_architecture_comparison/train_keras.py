"""The four Keras arms of Table 5, one script.

    VGG16 · ResNet50 · ConvNeXt-Tiny · EfficientNetV2-B0

Shares the settings of every other stage-2 arm (docs/METHODOLOGY.md):
ImageNet-pretrained backbone fine-tuned end to end, 224 px, up to 300 epochs
with early stopping at patience 100, Equation 2 class weights, mixed precision,
and one seed reaching every source of randomness.

**Mixed precision** (`mixed_float16`, with the softmax output kept in float32) is
what every stage-2 arm trains in — Ultralytics' AMP for the YOLO arms, torch
autocast for ViT-B/16. It is also what lets the four backbones be fine-tuned end
to end at their reference batch sizes on a 12 GB GPU: ConvNeXt-Tiny at batch 64
does not fit in float32. Keras wraps the optimizer in a dynamic loss scale.

Per-architecture details that are properties of the architecture rather than of
the comparison:

  * **Input preprocessing** is the one each backbone was pretrained with, applied
    identically when training and when predicting. VGG16 and ResNet50 expect
    their `preprocess_input` (BGR, mean-centred); ConvNeXt and EfficientNetV2
    rescale internally and take raw 0-255 input, so applying `preprocess_input`
    there would normalise twice.
  * **Batch size and head** are fixed per architecture.
  * **Training recipe** is Keras': no online augmentation, and early stopping
    on validation loss with the best weights restored.

The pretrained weights are read from models/ (see envs/models.sha256); nothing is
downloaded at runtime.

Runs in the iml-tf environment. `run_comparison.py` materialises the fold and
calls this as a subprocess, so the two frameworks never share a process.

    python train_keras.py --arch resnet50 --train-dir <fold>/train --val-dir <fold>/val --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from protocol import dataset as ds
from protocol import determinism, metrics, paths

IMG_SIZE = 224
EPOCHS = 300
PATIENCE = 100
# Adam at 1e-4 for every arm: the rate at which a pretrained backbone can be
# fine-tuned without destroying its features, and the one the ViT arm uses.
LEARNING_RATE = 1e-4
PRECISION = "mixed_float16"

ARCHS = {
    "vgg16": {
        "builder": "VGG16",
        "weights": "vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5",
        "preprocess": "vgg16",
        "batch": 32,
        "head": [("dense", 512), ("bn", None), ("dropout", 0.5)],
    },
    "resnet50": {
        "builder": "ResNet50",
        "weights": "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5",
        "preprocess": "resnet50",
        "batch": 64,
        "head": [("bn", None), ("dropout", 0.4), ("dense", 256)],
    },
    "convnext_tiny": {
        "builder": "ConvNeXtTiny",
        "weights": "convnext_tiny_notop.h5",
        "preprocess": None,   # rescales internally; expects raw 0-255
        "batch": 64,
        "head": [("bn", None), ("dropout", 0.4)],
    },
    "efficientnetv2b0": {
        "builder": "EfficientNetV2B0",
        "weights": "efficientnetv2-b0_notop.h5",
        "preprocess": None,   # rescales internally; expects raw 0-255
        "batch": 8,
        "head": [("dropout", 0.3)],
    },
}


def build_model(arch: str, n_classes: int):
    import tensorflow as tf
    from tensorflow.keras import applications, layers, models

    spec = ARCHS[arch]
    base = getattr(applications, spec["builder"])(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False,
        weights=str(paths.model(spec["weights"])),
    )
    base.trainable = True   # fine-tuned end to end, like every stage-2 arm

    stack = [base, layers.GlobalAveragePooling2D()]
    for kind, value in spec["head"]:
        if kind == "dense":
            stack.append(layers.Dense(value, activation="relu"))
        elif kind == "bn":
            stack.append(layers.BatchNormalization())
        elif kind == "dropout":
            stack.append(layers.Dropout(value))
    # The output stays float32: softmax probabilities are what Equation 1 averages.
    stack.append(layers.Dense(n_classes, activation="softmax", dtype="float32"))

    model = models.Sequential(stack)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def make_dataset(directory: Path, class_names: list[str], arch: str, batch: int,
                 shuffle: bool, seed: int):
    """Load a class-directory tree, applying this architecture's preprocessing.

    Returns (dataset, file_paths); the paths are in the order the dataset yields
    its images, which is what lets predictions be matched back to subjects.
    """
    import tensorflow as tf
    from tensorflow.keras import applications

    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch,
        shuffle=shuffle,
        seed=seed,
    )
    file_paths = list(dataset.file_paths)
    name = ARCHS[arch]["preprocess"]
    if name:
        fn = getattr(applications, name).preprocess_input
        dataset = dataset.map(lambda x, y: (fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.prefetch(tf.data.AUTOTUNE), file_paths


def equation_2_weights(train_dir: Path, class_names: list[str]) -> dict[int, float]:
    """Equation 2 class weights, w_i = N / (C * n_i), in the form Keras expects.

    Same formula as `protocol.weighted_loss.equation_2`, restated here only
    because that module imports torch and this runs in the TensorFlow environment.
    """
    counts = [sum(1 for _ in (train_dir / name).glob("*")) for name in class_names]
    total, n = sum(counts), len(counts)
    return {i: total / (n * c) for i, c in enumerate(counts)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", required=True, choices=sorted(ARCHS))
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", default="quaternary", choices=["quaternary", "binary"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=paths.seed())
    parser.add_argument("--no-weighted", action="store_true")
    args = parser.parse_args()

    determinism.seed_tensorflow(args.seed)
    import tensorflow as tf

    tf.keras.mixed_precision.set_global_policy(PRECISION)

    class_names = ds.BINARY_CLASS_NAMES if args.task == "binary" else ds.CLASS_NAMES
    spec = ARCHS[args.arch]
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds, _ = make_dataset(args.train_dir, class_names, args.arch, spec["batch"], True, args.seed)
    val_ds, val_files = make_dataset(args.val_dir, class_names, args.arch, spec["batch"], False, args.seed)

    model = build_model(args.arch, len(class_names))
    class_weight = None if args.no_weighted else equation_2_weights(args.train_dir, class_names)
    if class_weight:
        print(f"class weights (Eq. 2): { {class_names[i]: round(w, 3) for i, w in class_weight.items()} }")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.patience, restore_best_weights=True
        ),
        tf.keras.callbacks.CSVLogger(str(args.out / f"history_{args.arch}.csv")),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs,
        callbacks=callbacks, class_weight=class_weight, verbose=2,
    )

    # --- predict the held-out fold, with the same preprocessing -------------
    probs = model.predict(val_ds, verbose=0)
    if len(probs) != len(val_files):
        raise SystemExit(f"prediction/file mismatch: {len(probs)} vs {len(val_files)}")

    true_idx = np.array([class_names.index(Path(f).parent.name) for f in val_files], dtype=np.int16)
    subjects = np.array([ds.case_id(Path(f).name) for f in val_files], dtype=object)
    np.savez_compressed(
        args.out / f"oof_{args.arch}.npz",
        true_idx=true_idx, subject=subjects, probs=probs,
        class_names=np.array(class_names, dtype=object),
    )

    n = len(class_names)
    confusion = np.zeros((n, n), dtype=int)
    for t, p in zip(true_idx, probs.argmax(axis=1)):
        confusion[t, int(p)] += 1
    summary = metrics.summarize(confusion, class_names)

    epochs_run = len(history.history["loss"])
    payload = {
        "arch": args.arch,
        "task": args.task,
        "seed": args.seed,
        "batch": spec["batch"],
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "precision": PRECISION,
        "backbone": "fine-tuned end to end",
        "pretrained_weights": spec["weights"],
        "preprocess_input": spec["preprocess"],
        "weighted": not args.no_weighted,
        "parameters": int(model.count_params()),
        "epochs_declared": args.epochs,
        "epochs_run": epochs_run,
        "patience": args.patience,
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        "image_level": summary,
        "confusion": confusion.tolist(),
    }
    (args.out / f"metrics_{args.arch}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n{args.arch}: image-level {summary['correct']}/{summary['total']} = "
          f"{summary['accuracy']:.4f}, macro F1 {summary['macro_f1']:.4f}, {epochs_run} epochs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
