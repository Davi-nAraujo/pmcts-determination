"""What produced a result: code, environment, data and weights.

Every result unit stores one of these next to its numbers, so that a bug fixed
partway through the runs can be traced to exactly the units it affects, and so that a unit
produced on a machine that drifted from the reference is visible as such.

    commit      the git commit of this checkout, and whether the tree was dirty
    machine     $IML_MACHINE — who ran it (the hostname is not recorded: it
                often carries a username, and results are public)
    gpu         model, NVIDIA driver, memory
    framework   CUDA and cuDNN as the framework reports them, framework versions
    packages    installed distributions compared with envs/<env>.lock
    dataset     aggregate SHA-256 of the corpus, compared with envs/dataset.sha256
    models      every file in envs/models.sha256, checked in models/

The expensive parts (hashing 1.6 GB of images and 0.7 GB of weights) are cached
per process. Imports stay framework-free at module level: this runs in both the
torch and the TensorFlow environment.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

ENVS_DIR = Path(__file__).resolve().parents[2] / "envs"


# --- code ---------------------------------------------------------------------

def commit() -> dict:
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                              text=True, check=False)

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return {"commit": None, "dirty": None, "note": "not a git checkout"}
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}


# --- hardware -----------------------------------------------------------------

def gpu() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        return {"name": None, "driver": None, "memory_mib": None}
    name, driver, memory = (part.strip() for part in out[0].split(","))
    return {"name": name, "driver": driver, "memory_mib": int(memory), "count": len(out)}


def framework() -> dict:
    """CUDA/cuDNN and the framework version, from whichever framework is installed."""
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        return {
            "name": "torch",
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu_visible": torch.cuda.is_available(),
        }
    import tensorflow as tf

    build = tf.sysconfig.get_build_info()
    return {
        "name": "tensorflow",
        "version": tf.__version__,
        "cuda": build.get("cuda_version"),
        "cudnn": build.get("cudnn_version"),
        "gpu_visible": bool(tf.config.list_physical_devices("GPU")),
    }


# --- packages -----------------------------------------------------------------

def _normalise(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def _is_vendored(dist) -> bool:
    """True for a distribution that ships inside another package's `_vendor` tree.

    setuptools bundles its own copies of packaging, zipp, tomli and seven more,
    each with a full .dist-info. Importing setuptools — or distutils, which the
    precedence hook routes to it — puts that tree on sys.path, and from then on
    `metadata.distributions()` enumerates the bundled copies alongside the real
    ones. They are not installed packages and comparing them with the lock
    invents a drift that never happened: the run that imports setuptools first
    reports ten extra packages and a downgraded `packaging`, purely because of
    the order units happen to run in inside one process.
    """
    try:
        location = getattr(dist, "_path", None)
        return "_vendor" in Path(str(location)).parts if location else False
    except (TypeError, ValueError):
        return False


def installed() -> dict[str, str]:
    from importlib import metadata

    found = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name or _is_vendored(dist):
            continue
        # First occurrence wins: sys.path order decides which copy would actually
        # be imported, so a later duplicate must not overwrite the real one.
        found.setdefault(_normalise(name), dist.version)
    for tool in ("pip", "setuptools", "wheel"):
        found.pop(tool, None)
    return found


def read_lock(stem: str) -> dict[str, str]:
    locked = {}
    for line in (ENVS_DIR / f"{stem}.lock").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        name, _, version = line.partition("==")
        locked[_normalise(name)] = version
    return locked


def packages(stem: str) -> dict:
    """Compare the running environment with its lock, package by package."""
    have, want = installed(), read_lock(stem)
    differs = {n: {"lock": v, "installed": have.get(n)} for n, v in want.items() if have.get(n) != v}
    extra = sorted(set(have) - set(want))
    return {"lock": f"envs/{stem}.lock", "matches_lock": not differs and not extra,
            "differs": differs, "not_in_lock": extra, "count": len(have)}


# --- data and weights ---------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def corpus_files(root: Path) -> list[Path]:
    """Every image under the corpus root, in a machine-independent order."""
    from protocol import dataset as ds

    return sorted((p for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in ds.IMAGE_SUFFIXES),
                  key=lambda p: p.relative_to(root).as_posix())


def relative_name(path: Path, root: Path) -> str:
    """POSIX relative path in Unicode NFC. Region directories carry an accent
    (`Crânio`), which some filesystems store decomposed; normalising keeps the
    digest identical wherever the package is unpacked."""
    import unicodedata

    return unicodedata.normalize("NFC", path.relative_to(root).as_posix())


def file_hashes(root: Path) -> list[tuple[str, str]]:
    """(relative path, sha256) for every image, sorted by path."""
    pairs = [(relative_name(p, root), sha256_file(p)) for p in corpus_files(root)]
    return sorted(pairs)


def aggregate_digest(hashes: list[tuple[str, str]]) -> str:
    """One SHA-256 over the sorted `path<TAB>sha256` lines.

    Any added, removed, renamed or altered image changes it, and it reveals
    nothing about individual files — the per-file hashes stay private.
    """
    digest = hashlib.sha256()
    for rel, value in hashes:
        digest.update(f"{rel}\t{value}\n".encode("utf-8"))
    return digest.hexdigest()


@functools.lru_cache(maxsize=None)
def dataset(root: str | None = None) -> dict:
    from protocol import paths

    root_path = Path(root) if root else paths.data()
    hashes = file_hashes(root_path)
    value = aggregate_digest(hashes)
    reference = read_digest_file(ENVS_DIR / "dataset.sha256")
    return {"images": len(hashes), "sha256": value,
            "matches_reference": reference.get("sha256") == value if reference else None}


def read_digest_file(path: Path) -> dict:
    """envs/dataset.sha256: `<sha256>  <name>  <n images>`."""
    if not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            value, name, count = line.split()
            return {"sha256": value, "name": name, "images": int(count)}
    return {}


@functools.lru_cache(maxsize=None)
def models() -> dict:
    from protocol import paths

    manifest = ENVS_DIR / "models.sha256"
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value, name = line.split(maxsplit=1)
            expected[name.strip()] = value
    problems = {}
    for name, value in expected.items():
        path = paths.models() / name
        if not path.exists():
            problems[name] = "missing"
        elif sha256_file(path) != value:
            problems[name] = "checksum differs"
    return {"manifest": "envs/models.sha256", "files": len(expected),
            "all_match": not problems, "problems": problems}


# --- the fingerprint ----------------------------------------------------------

def collect(stem: str | None = None, include_data: bool = True) -> dict:
    """The full fingerprint for the running environment."""
    fw = framework()
    stem = stem or ("iml-torch" if fw["name"] == "torch" else "iml-tf")
    result = {
        "code": commit(),
        "machine": os.environ.get("IML_MACHINE") or None,
        "seed": int(os.environ.get("IML_SEED", "42")),
        "python": platform.python_version(),
        "gpu": gpu(),
        "framework": fw,
        "packages": packages(stem),
    }
    if include_data:
        result["dataset"] = dataset()
        result["models"] = models()
    return result


def warnings(fp: dict) -> list[str]:
    """Human-readable reasons a fingerprint should not produce reportable results."""
    out = []
    if not fp.get("machine"):
        out.append("IML_MACHINE is not set: results will not say which machine produced them")
    if fp["code"].get("commit") is None:
        out.append("not a git checkout: results cannot be tied to a commit")
    elif fp["code"].get("dirty"):
        out.append("uncommitted changes in tracked files")
    if not fp["packages"]["matches_lock"]:
        out.append(f"environment differs from {fp['packages']['lock']}")
    if not fp["framework"].get("gpu_visible"):
        out.append("framework sees no GPU")
    if "dataset" in fp and fp["dataset"]["matches_reference"] is False:
        out.append("dataset differs from envs/dataset.sha256")
    if "models" in fp and not fp["models"]["all_match"]:
        out.append(f"model files: {fp['models']['problems']}")
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(collect(include_data="--no-data" not in sys.argv), indent=2))
