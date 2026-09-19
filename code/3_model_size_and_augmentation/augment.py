"""Offline augmentation (Albumentations) of a fold's training split.

Writes an augmented copy of a class-directory tree and never touches its input.
Four properties make the augmented set a reproducible object rather than a side
effect:

  1. **Input and output are different directories**, so re-running cannot
     multiply the set.
  2. **The multiplier is a parameter** (`n_aug` copies per original, 4 = 5x).
  3. **It is seeded through Albumentations itself.** Albumentations 2.x draws
     from the generator of its `Compose`, not from Python's or NumPy's global
     state, so seeding those alone leaves every draw unseeded.
  4. **It records its library versions and exact counts** in
     `_augmentation_manifest.json`.

Augmentation applies to a fold's training images only, so a 5x expansion of a
training fold is ~2000 x 5 images; the exact figure is written to the manifest
rather than inferred.

The transform list is the manuscript's pipeline, including `A.Blur`, which is
named explicitly so the paper can list it.

    python augment.py --input <fold>/train --output <work>/aug/train -n 4 --seed 42
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

INPUT_SIZE = 640


def build_transform(size: int = INPUT_SIZE, seed: int = 42):
    """The manuscript's pipeline.

    Transformations were chosen to preserve the morphological integrity of
    skeletal structures; grid-based deformations, which would distort the
    anatomy the classifier is meant to read, are deliberately absent.
    """
    import albumentations as A

    return A.Compose([
        A.OneOf([
            A.RandomResizedCrop(size=(size, size), scale=(0.6, 1.0), p=1.0),
            A.Rotate(limit=30, p=1.0),
        ], p=0.7),
        A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.3),
        A.ImageCompression(quality_range=(85, 100), p=0.4),
        A.Blur(blur_limit=3, p=0.3),
        A.GaussNoise(std_range=(0.1, 0.2), p=0.3),
        A.HorizontalFlip(p=0.5),
        A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),
    ], seed=seed)


def augment_tree(input_dir: Path, output_dir: Path, n_aug: int, seed: int = 42,
                 include_originals: bool = True, size: int = INPUT_SIZE) -> dict:
    """Write an augmented copy of a class-directory tree. Never touches the input.

    Returns a manifest recording the library version, the seed and the exact
    counts — everything needed to regenerate the set or to state in the paper
    what was actually produced.
    """
    import albumentations as A

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    transform = build_transform(size, seed=seed)

    counts = {}
    for class_dir in sorted(d for d in input_dir.iterdir() if d.is_dir()):
        dest = output_dir / class_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        originals = sorted(p for p in class_dir.iterdir()
                           if p.is_file() and p.suffix.lower() in
                           {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})

        generated = 0
        for source in originals:
            if include_originals:
                # Symlink the original: it is unmodified, so copying it would
                # duplicate the corpus for no reason.
                (dest / source.name).symlink_to(source.resolve())

            image = cv2.imread(str(source))
            if image is None:
                print(f"  WARNING: unreadable, skipped: {source}")
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            stem, suffix = source.stem, source.suffix
            for i in range(1, n_aug + 1):
                out = transform(image=rgb)["image"]
                cv2.imwrite(str(dest / f"{stem}_aug{i}{suffix}"),
                            cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
                generated += 1

        counts[class_dir.name] = {
            "originals": len(originals),
            "generated": generated,
            "total": (len(originals) if include_originals else 0) + generated,
        }

    manifest = {
        "input": str(input_dir),
        "output": str(output_dir),
        "n_aug_per_image": n_aug,
        "include_originals": include_originals,
        "expansion_factor": (1 + n_aug) if include_originals else n_aug,
        "seed": seed,
        "input_size": size,
        "albumentations_version": A.__version__,
        "opencv_version": cv2.__version__,
        "per_class": counts,
        "total_originals": sum(c["originals"] for c in counts.values()),
        "total_generated": sum(c["generated"] for c in counts.values()),
        "total_images": sum(c["total"] for c in counts.values()),
    }
    (output_dir / "_augmentation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="class-directory tree (read-only)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("-n", "--num-augmentations", type=int, default=4,
                        help="augmented copies per original; 4 gives the 5x of the manuscript")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=INPUT_SIZE)
    parser.add_argument("--no-originals", action="store_true",
                        help="write only augmented images (the 'augmented only' condition)")
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        raise SystemExit("input and output must differ — this never writes in place")

    manifest = augment_tree(
        args.input, args.output, args.num_augmentations, seed=args.seed,
        include_originals=not args.no_originals, size=args.size,
    )

    print(f"{manifest['input']} -> {manifest['output']}")
    print(f"albumentations {manifest['albumentations_version']}, seed {manifest['seed']}, "
          f"{manifest['expansion_factor']}x")
    for name, counts in manifest["per_class"].items():
        print(f"  {name:20s} {counts['originals']:>5} originals + {counts['generated']:>6} "
              f"generated = {counts['total']:>6}")
    print(f"  {'TOTAL':20s} {manifest['total_originals']:>5} + {manifest['total_generated']:>6} "
          f"= {manifest['total_images']:>6}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
