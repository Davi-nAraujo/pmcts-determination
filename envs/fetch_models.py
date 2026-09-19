"""Assemble the pretrained-weights package (models/) from upstream, once.

Maintainers only. Collaborators receive models/ with the data package and never
run this: the pipeline loads every backbone from a local path and never
downloads at runtime, so that three machines cannot silently start from three
different "latest" checkpoints.

    source ./env.sh
    HF_HUB_OFFLINE=0 $IML_PYTHON envs/fetch_models.py            # fetch what is missing
    HF_HUB_OFFLINE=0 $IML_PYTHON envs/fetch_models.py --verify   # re-download and compare
    $IML_PYTHON envs/fetch_models.py --write-manifest              # rewrite envs/models.sha256

Sources:
  * Ultralytics checkpoints and the plotting font: the ultralytics/assets GitHub
    releases that ultralytics 8.4.32 itself downloads from.
  * Keras ImageNet weights: fetched by Keras' own `get_file` inside the iml-tf
    environment, which checks each file against the hash in the Keras source.
  * ViT-B/16: the Hugging Face repository of the pinned timm tag.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

ULTRALYTICS_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
ULTRALYTICS_ASSETS = "https://github.com/ultralytics/assets/releases/download/v0.0.0"

# The ViT-B/16 checkpoint, pinned by tag. `vit_base_patch16_224` without a tag
# resolves to this one in timm 1.0.29; naming it keeps a timm upgrade from
# changing the pretraining underneath the benchmark.
VIT_TAG = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
VIT_FILE = f"{VIT_TAG}.safetensors"

# filename -> (kind, source)
FILES = {
    # Stage 2 YOLO arms, stage 3 scales, stages 5-7.
    "yolo26n-cls.pt": ("url", f"{ULTRALYTICS_RELEASE}/yolo26n-cls.pt"),
    "yolo26s-cls.pt": ("url", f"{ULTRALYTICS_RELEASE}/yolo26s-cls.pt"),
    "yolo26m-cls.pt": ("url", f"{ULTRALYTICS_RELEASE}/yolo26m-cls.pt"),
    "yolo11n-cls.pt": ("url", f"{ULTRALYTICS_RELEASE}/yolo11n-cls.pt"),
    # Not trained on: Ultralytics' AMP self-check loads this detector at the start
    # of every training run, and would download it if it were missing.
    "yolo26n.pt": ("url", f"{ULTRALYTICS_RELEASE}/yolo26n.pt"),
    "Arial.ttf": ("url", f"{ULTRALYTICS_ASSETS}/Arial.ttf"),
    # Stage 2 Keras arms (include_top=False).
    "vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5": ("keras", "VGG16"),
    "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5": ("keras", "ResNet50"),
    "convnext_tiny_notop.h5": ("keras", "ConvNeXtTiny"),
    "efficientnetv2-b0_notop.h5": ("keras", "EfficientNetV2B0"),
    # Stage 2 ViT arm.
    VIT_FILE: ("hf", f"timm/{VIT_TAG}"),
}

MANIFEST = HERE / "models.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, kind: str, source: str, dest_dir: Path) -> Path:
    dest = dest_dir / name
    if kind == "url":
        print(f"  {name} <- {source}")
        with urllib.request.urlopen(source) as response, open(dest, "wb") as out:
            shutil.copyfileobj(response, out)
    elif kind == "hf":
        from huggingface_hub import hf_hub_download

        print(f"  {name} <- huggingface.co/{source}")
        cached = hf_hub_download(repo_id=source, filename="model.safetensors",
                                 cache_dir=str(dest_dir / ".hf"))
        shutil.copy(cached, dest)
        shutil.rmtree(dest_dir / ".hf", ignore_errors=True)
    elif kind == "keras":
        interpreter = os.environ.get("IML_PYTHON_TF")
        if not interpreter:
            raise SystemExit("IML_PYTHON_TF is not set; source ./env.sh")
        print(f"  {name} <- keras.applications.{source}(weights='imagenet', include_top=False)")
        keras_home = dest_dir / ".keras"
        env = {**os.environ, "KERAS_HOME": str(keras_home), "CUDA_VISIBLE_DEVICES": "",
               "TF_CPP_MIN_LOG_LEVEL": "2"}
        subprocess.run(
            [interpreter, "-c",
             f"import keras; keras.applications.{source}(weights='imagenet', include_top=False)"],
            env=env, check=True,
        )
        shutil.copy(keras_home / "models" / name, dest)
        shutil.rmtree(keras_home, ignore_errors=True)
    else:
        raise ValueError(kind)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=None, help="default: $IML_MODELS")
    parser.add_argument("--verify", action="store_true",
                        help="re-download every file and compare it with the local copy")
    parser.add_argument("--write-manifest", action="store_true",
                        help="rewrite envs/models.sha256 from the local files")
    args = parser.parse_args()

    models = args.models or Path(os.environ.get("IML_MODELS", HERE.parent / "models"))
    models.mkdir(parents=True, exist_ok=True)

    problems = []
    if not args.write_manifest:
        for name, (kind, source) in FILES.items():
            local = models / name
            if local.exists() and not args.verify:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                fresh = fetch(name, kind, source, Path(tmp))
                if local.exists():
                    same = sha256(fresh) == sha256(local)
                    print(f"    {'identical to' if same else 'DIFFERS from'} the local copy")
                    if not same:
                        problems.append(name)
                else:
                    shutil.move(str(fresh), local)

    missing = [name for name in FILES if not (models / name).exists()]
    if missing:
        raise SystemExit(f"missing from {models}: {missing}")

    if args.write_manifest:
        lines = [f"{sha256(models / name)}  {name}" for name in sorted(FILES)]
        MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {MANIFEST} ({len(lines)} files)")

    if problems:
        print(f"\n{len(problems)} local file(s) differ from upstream: {problems}")
        return 1
    print("\nmodels/ complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
