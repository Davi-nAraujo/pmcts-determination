#!/usr/bin/env bash
# Environment for the pipeline.  Source it, do not execute it:
#
#     source ./env.sh
#
# Every path the pipeline touches is derived from here, so the tree can be moved
# or cloned without editing a single script.  Each IML_* variable can be set
# before sourcing to override its default (e.g. IML_DATA pointing at the data
# package somewhere else on disk).

# Resolve the repository root from this file's own location, so sourcing it
# from a subdirectory still works.
IML_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export IML_ROOT

# --- inputs (from the data package, never committed) ------------------------
# The corpus is read-only as far as this pipeline is concerned.  Nothing under
# IML_DATA is ever written to; derived trees go to IML_WORK.
export IML_DATA="${IML_DATA:-$IML_ROOT/data/dataset_final_140pacientes}"
export IML_MODELS="${IML_MODELS:-$IML_ROOT/models}"     # pretrained weights
export IML_PRIVATE="${IML_PRIVATE:-$IML_ROOT/private}"  # provenance tables

# --- outputs ----------------------------------------------------------------
export IML_RESULTS="${IML_RESULTS:-$IML_ROOT/results}"  # per-stage results, mirrors code/
export IML_WORK="${IML_WORK:-$IML_ROOT/work}"           # derived datasets, temp fold trees
export IML_LOGS="${IML_LOGS:-$IML_ROOT/logs}"           # stdout of long runs

# --- code -------------------------------------------------------------------
# `code/` only.  PYTHONPATH is replaced, not extended: anything a shell profile
# put there (a ROS install, another project) would otherwise be importable from
# inside the pipeline and could shadow a real dependency.
export PYTHONPATH="$IML_ROOT/code"

# --- interpreters -----------------------------------------------------------
# Built by envs/setup_envs.sh.  iml-torch runs everything except stage 2's four
# Keras arms, which run_comparison.py launches under iml-tf.
if [ -z "${IML_CONDA_BASE:-}" ]; then
    if command -v conda >/dev/null 2>&1; then
        IML_CONDA_BASE="$(conda info --base 2>/dev/null)"
    elif [ -n "${CONDA_EXE:-}" ]; then
        IML_CONDA_BASE="$(dirname "$(dirname "$CONDA_EXE")")"
    fi
fi
export IML_CONDA_BASE
export IML_PYTHON="${IML_PYTHON:-$IML_CONDA_BASE/envs/iml-torch/bin/python}"
export IML_PYTHON_TF="${IML_PYTHON_TF:-$IML_CONDA_BASE/envs/iml-tf/bin/python}"

# --- reproducibility --------------------------------------------------------
# One seed for the whole study: fold assignment, augmentation draws and training
# initialisation all derive from it, and every framework is passed it explicitly.
export IML_SEED="${IML_SEED:-42}"
export PYTHONHASHSEED="$IML_SEED"
# Required by torch.use_deterministic_algorithms for cuBLAS on CUDA >= 10.2.
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
# TensorFlow's oneDNN CPU kernels reorder floating-point sums between runs.
export TF_ENABLE_ONEDNN_OPTS="0"

# --- no runtime downloads ---------------------------------------------------
# Every weight file comes from IML_MODELS.  Ultralytics keeps its settings in a
# directory inside this checkout rather than in the user's home, so each machine
# starts from the same defaults; the Hugging Face hub is not consulted.
export YOLO_CONFIG_DIR="$IML_WORK/ultralytics"
export YOLO_OFFLINE="true"
export HF_HUB_OFFLINE="1"

mkdir -p "$IML_RESULTS" "$IML_WORK" "$IML_LOGS" "$YOLO_CONFIG_DIR"

echo "IML_ROOT      = $IML_ROOT"
echo "IML_DATA      = $IML_DATA"
echo "IML_MODELS    = $IML_MODELS"
echo "IML_RESULTS   = $IML_RESULTS"
echo "IML_PYTHON    = $IML_PYTHON"
echo "IML_PYTHON_TF = $IML_PYTHON_TF"
echo "IML_SEED      = $IML_SEED"
for _py in "$IML_PYTHON" "$IML_PYTHON_TF"; do
    [ -x "$_py" ] || echo "WARNING: interpreter not found: $_py — run envs/setup_envs.sh"
done
unset _py
