"""Path resolution for every stage of the pipeline.

One place decides where things live, so a script's output location never
depends on which file you read. Everything is set by `env.sh`, and a missing
variable is an error rather than a silent fallback to somebody's home directory.
"""

from __future__ import annotations

import os
from pathlib import Path


class ConfigError(RuntimeError):
    """Raised when the environment is not set up, with what to do about it."""


def _require(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise ConfigError(
            f"{name} is not set. Run `source ./env.sh` from the repository root "
            f"before invoking any stage."
        )
    return Path(value)


def root() -> Path:
    """Repository root."""
    return _require("IML_ROOT")


def data() -> Path:
    """The corpus. Read-only: no stage writes anything under this path."""
    path = _require("IML_DATA")
    if not path.exists():
        raise ConfigError(f"IML_DATA does not exist: {path}")
    return path


def results(stage: str | None = None) -> Path:
    """Results directory, optionally for one stage (created on demand)."""
    base = _require("IML_RESULTS")
    path = base / stage if stage else base
    path.mkdir(parents=True, exist_ok=True)
    return path


def work(name: str | None = None) -> Path:
    """Scratch space for derived datasets and temporary fold trees.

    Everything here is reproducible from `data()` plus a seed, so it can be
    deleted at any time and is never committed.
    """
    base = _require("IML_WORK")
    path = base / name if name else base
    path.mkdir(parents=True, exist_ok=True)
    return path


def models() -> Path:
    """Pretrained weights."""
    return _require("IML_MODELS")


def model(filename: str) -> Path:
    """One pretrained file from the data package, checked to exist.

    Nothing is downloaded at runtime: a missing file is an error that says which
    file and where, not a silent fetch from the internet.
    """
    path = models() / filename
    if not path.exists():
        available = sorted(p.name for p in models().iterdir()) if models().exists() else []
        raise ConfigError(
            f"Model weights not found: {path}\n"
            f"Available in {models()}: {', '.join(available) or '(none)'}"
        )
    return path


def private() -> Path:
    """Provenance tables from the private package (identifiers; never committed)."""
    return _require("IML_PRIVATE")


def provenance() -> Path:
    """Where stage 1 reads and writes its index tables.

    They carry PatientID, StudyDate and DICOM UIDs, so they live in the private
    package, never in the repository: $IML_PRIVATE/provenance unless IML_PREPROC
    overrides it.
    """
    override = os.environ.get("IML_PREPROC")
    return Path(override) if override else private() / "provenance"


def dicom() -> Path:
    """The source DICOM archive. Not part of any package; stage 1 only."""
    path = _require("IML_DICOM")
    if not path.exists():
        raise ConfigError(f"IML_DICOM does not exist: {path}")
    return path


def logs() -> Path:
    base = _require("IML_LOGS")
    base.mkdir(parents=True, exist_ok=True)
    return base


def seed() -> int:
    """The single seed for the study: folds, augmentation and initialisation."""
    return int(os.environ.get("IML_SEED", "42"))


def tensorflow_env(interpreter: str | Path | None = None) -> dict[str, str]:
    """Environment for launching the iml-tf interpreter directly.

    tensorflow[and-cuda] ships the CUDA libraries as pip wheels that are not on
    the loader path; without them TensorFlow reports no GPU and silently trains
    on CPU. `conda activate iml-tf` sets LD_LIBRARY_PATH through the hook
    envs/setup_envs.sh installs, but a subprocess that calls the interpreter by
    path never runs that hook, so the same directories are added here.
    """
    interpreter = Path(interpreter or os.environ.get("IML_PYTHON_TF", ""))
    site_packages = interpreter.parent.parent / "lib" / "python3.11" / "site-packages"
    env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": os.environ.get("TF_CPP_MIN_LOG_LEVEL", "2"),
           "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    nvidia = site_packages / "nvidia"
    if nvidia.is_dir():
        lib_dirs = [str(d) for d in sorted(nvidia.glob("*/lib")) if d.is_dir()]
        lib_dirs.append(str(site_packages / "tensorflow"))
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + ([existing] if existing else []))
    return env


# Most specific first, so a path under IML_WORK is not rendered as $IML_ROOT/work.
_PORTABLE_ORDER = ("IML_WORK", "IML_RESULTS", "IML_DATA", "IML_MODELS", "IML_PRIVATE",
                   "IML_LOGS", "IML_ROOT", "IML_CONDA_BASE", "HOME")


def portable(text: str) -> str:
    """Replace machine-specific absolute prefixes with `$IML_*` placeholders.

    Everything written into results/ is committed and merged across machines, so
    it must not carry one machine's directory layout or its user's name.
    """
    for name in _PORTABLE_ORDER:
        prefix = os.environ.get(name)
        if prefix and len(prefix) > 1:
            text = text.replace(prefix.rstrip("/"), f"${name}")
    return text


def resolve() -> dict[str, str]:
    """Every resolved path, for printing in a preflight check."""
    return {
        "IML_ROOT": str(root()),
        "IML_DATA": str(data()),
        "IML_RESULTS": str(results()),
        "IML_WORK": str(work()),
        "IML_MODELS": str(models()),
        "IML_PRIVATE": str(private()),
        "IML_LOGS": str(logs()),
        "IML_SEED": str(seed()),
    }


if __name__ == "__main__":
    for key, value in resolve().items():
        print(f"{key:12s} = {value}")
