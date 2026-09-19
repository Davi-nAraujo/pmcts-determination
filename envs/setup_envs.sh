#!/usr/bin/env bash
# Build the two conda environments the pipeline runs in, from the lockfiles.
#
#   envs/setup_envs.sh                  build iml-torch and iml-tf from envs/*.lock
#   envs/setup_envs.sh --force          replace environments that already exist
#   envs/setup_envs.sh --suffix -check  build as iml-torch-check / iml-tf-check,
#                                       e.g. to verify the locks without touching
#                                       the working environments
#   envs/setup_envs.sh --relock         maintainers only: resolve from
#                                       envs/*.requirements.txt and rewrite the locks
#
# Python comes from conda-forge; every other package comes from pip, installed
# from the lock with --no-deps so nothing is re-resolved on a collaborator's
# machine. torch is the CUDA 12.1 wheel from download.pytorch.org, which the
# lock names explicitly.
#
# iml-tf also gets an activation hook: tensorflow[and-cuda] ships the CUDA
# libraries as pip wheels that are not on the loader path, and without the hook
# TensorFlow reports no GPU and silently trains on CPU.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_VERSION="3.11.15"
TORCH_INDEX="https://download.pytorch.org/whl/cu121"

force=0
relock=0
suffix=""
while [ $# -gt 0 ]; do
    case "$1" in
        --force) force=1 ;;
        --relock) relock=1 ;;
        --suffix) suffix="$2"; shift ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

command -v conda >/dev/null 2>&1 || { echo "conda is not on PATH" >&2; exit 1; }
BASE="$(conda info --base)"
# Whatever a shell profile put on PYTHONPATH (a ROS install, another project)
# must not leak into the installed or frozen package set.
unset PYTHONPATH

write_lock() {
    local py="$1" stem="$2"
    {
        echo "# Exact package set of the $stem environment: the frozen package list of an"
        echo "# environment built from envs/$stem.requirements.txt on python $PYTHON_VERSION"
        echo "# (conda-forge). Installed by envs/setup_envs.sh with --no-deps, so nothing is"
        echo "# re-resolved. Regenerate only through envs/setup_envs.sh --relock."
        if [ "$stem" = "iml-torch" ]; then
            echo "--extra-index-url $TORCH_INDEX"
        fi
        echo
        "$py" -m pip list --format=freeze | grep -viE '^(pip|setuptools|wheel)=='
    } > "$HERE/$stem.lock"
    echo "wrote $HERE/$stem.lock"
}

install_tf_hook() {
    local prefix="$1"
    mkdir -p "$prefix/etc/conda/activate.d"
    cat > "$prefix/etc/conda/activate.d/nvidia_libs.sh" <<'EOF'
#!/usr/bin/env bash
# TensorFlow's pip CUDA wheels are not on the default loader path, so TF reports
# "Cannot dlopen some GPU libraries" and silently falls back to CPU. Point the
# loader at every nvidia/*/lib directory in this environment.
_sp="$CONDA_PREFIX/lib/python3.11/site-packages"
if [ -d "$_sp/nvidia" ]; then
  _nv=$(find "$_sp/nvidia" -maxdepth 2 -name lib -type d 2>/dev/null | sort | tr '\n' ':')
  export LD_LIBRARY_PATH="${_nv}${_sp}/tensorflow${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset _sp _nv
EOF
}

build() {
    local stem="$1"
    local name="$stem$suffix"
    local prefix="$BASE/envs/$name"
    local py="$prefix/bin/python"

    echo "=== $name ==="
    if [ -d "$prefix" ]; then
        if [ "$force" -eq 1 ]; then
            conda env remove -y -n "$name"
        else
            echo "$name already exists; pass --force to replace it" >&2
            return 1
        fi
    fi

    conda create -y -n "$name" --override-channels -c conda-forge "python=$PYTHON_VERSION" pip
    if [ "$relock" -eq 1 ]; then
        "$py" -m pip install --no-cache-dir -r "$HERE/$stem.requirements.txt"
        write_lock "$py" "$stem"
    else
        "$py" -m pip install --no-cache-dir --no-deps -r "$HERE/$stem.lock"
    fi
    "$py" -m pip check

    if [ "$stem" = "iml-tf" ]; then
        install_tf_hook "$prefix"
        CONDA_PREFIX="$prefix" bash -c "source '$prefix/etc/conda/activate.d/nvidia_libs.sh' && \
            TF_CPP_MIN_LOG_LEVEL=2 '$py' -c 'import tensorflow as tf; g = tf.config.list_physical_devices(\"GPU\"); print(\"GPU:\", g); assert g, \"TensorFlow sees no GPU\"'"
    else
        "$py" -c 'import torch; print("GPU:", torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
    fi
}

build iml-torch
build iml-tf
echo
echo "done. Next: source ./env.sh && \$IML_PYTHON code/protocol/check_environment.py"
