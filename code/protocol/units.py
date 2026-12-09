"""Units of work: what one machine runs, and how its result is written.

A unit is one configuration across all five folds (or, in stage 3, one
fixed-split training run; in stage 7, one seed of the final model), always run start to finish on one machine. Stages are
sequential; units within a stage are independent and can be split across
machines (docs/WORK_SPLIT.md).

Every unit writes a self-contained directory

    results/<stage>/<unit>/
        unit.json          the unit's table row and its full detail
        fingerprint.json   commit, environment, data and weights, one entry per
                           invocation (a resumed unit shows every run that fed it)
        ...                per-fold traces, out-of-fold predictions, confusions

and nothing else. Stage tables are built afterwards from whatever units exist by
`protocol/aggregate.py`, so units produced on different machines merge without
overwriting each other.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from protocol import fingerprint, paths

STAGE_DIRS = {
    2: "2_baseline_architecture_comparison",
    3: "3_model_size_and_augmentation",
    4: "4_topsis_vikor_selection",
    5: "5_hyperparameter_optimization",
    6: "6_kfold_cross_validation",
    7: "7_final_training_and_evaluation",
    8: "8_grad_cam",
}

# --- the units of each stage, fixed before any is run ----------------------------

# Stage 2: the seven arms are screened by 5-fold CV and the best one (Table 5),
# YOLO26n, is carried into stages 3-7 (docs/METHODOLOGY.md). It is also the
# reference arm of the paired tests.
ARCHITECTURES = ["convnext_tiny", "efficientnetv2b0", "resnet50", "vgg16",
                 "vitb16", "yolo11n", "yolo26n"]
SELECTED_ARCHITECTURE = "yolo26n"
PREDECLARED_ARCHITECTURE = SELECTED_ARCHITECTURE  # old name, kept for compatibility

# Stage 3: scale x augmentation condition x task formulation.
SCALES = ["nano", "small", "medium"]
CONDITIONS = ["onlyours", "augyolo", "bothaug"]
TASKS = ["quaternary", "binary"]


def grid_cell(scale: str, condition: str, task: str) -> str:
    return f"{scale}_{condition}_{task}"


GRID_CELLS = [grid_cell(s, c, t) for t in TASKS for c in CONDITIONS for s in SCALES]

# Stage 5: one sequential genetic search.
TUNING_UNIT = "ga_search"

# Stage 6: the reported cross-validation, with and without Equation 2.
WEIGHTING_UNITS = {"eq2": True, "none": False}
REPORTED_CV_UNIT = "eq2"

# Stage 7: the final model under five seeds. Seed 42 is the delivered model; the
# other four give the seed-to-seed distribution. Declared here, before training.
FINAL_SEEDS = (42, 43, 44, 45, 46)
DELIVERED_SEED = 42


def seed_unit(seed: int) -> str:
    return f"seed_{seed}"


def expected(stage: int) -> list[str]:
    return {
        2: ARCHITECTURES,
        3: GRID_CELLS,
        5: [TUNING_UNIT],
        6: list(WEIGHTING_UNITS),
        7: [seed_unit(s) for s in FINAL_SEEDS],
    }.get(stage, [])


# --- reading and writing units ----------------------------------------------------

def unit_dir(stage: int, unit: str) -> Path:
    path = paths.results(STAGE_DIRS[stage]) / unit
    path.mkdir(parents=True, exist_ok=True)
    return path


def tensorflow_fingerprint() -> dict | None:
    """The TensorFlow environment's fingerprint, for units that also run there."""
    interpreter = os.environ.get("IML_PYTHON_TF")
    if not interpreter or not Path(interpreter).exists():
        return None
    env = {**paths.tensorflow_env(interpreter), "TF_CPP_MIN_LOG_LEVEL": "3"}
    out = subprocess.run([interpreter, "-m", "protocol.fingerprint", "--no-data"],
                         capture_output=True, text=True, env=env, check=False)
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        return {"error": out.stderr.strip().splitlines()[-1:] or "no output"}


def begin_unit(stage: int, unit: str, uses_tensorflow: bool = False) -> Path:
    """Create the unit directory and append this invocation's fingerprint.

    Prints any reason the environment should not produce reportable results,
    but does not refuse to run: a smoke test on a dirty tree is legitimate. The
    fingerprint makes the difference visible afterwards.
    """
    directory = unit_dir(stage, unit)
    fp = fingerprint.collect()
    fp["started_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if uses_tensorflow:
        fp["tensorflow_environment"] = tensorflow_fingerprint()

    record_path = directory / "fingerprint.json"
    runs = []
    if record_path.exists():
        runs = json.loads(record_path.read_text(encoding="utf-8")).get("runs", [])
    runs.append(fp)
    record_path.write_text(paths.portable(json.dumps({"runs": runs}, indent=2)), encoding="utf-8")

    for warning in fingerprint.warnings(fp):
        print(f"  WARNING [{unit}]: {warning}")
    return directory


def write_unit(stage: int, unit: str, row: dict, detail: dict | None = None) -> Path:
    """Write the unit's result. `row` is its line in the stage table."""
    from protocol import runner

    path = unit_dir(stage, unit) / "unit.json"
    runner.write_json(path, {
        "stage": STAGE_DIRS[stage],
        "unit": unit,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "row": row,
        "detail": detail or {},
    })
    return path


def load_units(stage: int) -> dict[str, dict]:
    """Every finished unit of a stage, keyed by unit name."""
    base = paths.results(STAGE_DIRS[stage])
    units = {}
    for path in sorted(base.glob("*/unit.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        fp_path = path.parent / "fingerprint.json"
        if fp_path.exists():
            payload["fingerprints"] = json.loads(fp_path.read_text(encoding="utf-8"))["runs"]
        units[payload["unit"]] = payload
    return units
