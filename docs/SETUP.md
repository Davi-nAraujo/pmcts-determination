# Setup — from a fresh clone to a verified machine

Every machine that produces results must pass all six steps. They check that
the code, the environments, the data and the pretrained weights are identical to
the reference, so that a unit run on one machine is interchangeable with the
same unit run on another.

## 1. Clone

```bash
git clone <repository> iml && cd iml
git log -1 --format=%H          # every result records this commit
```

Do not edit tracked files on a machine that produces results: a unit run on a
dirty tree is flagged as such in its fingerprint and in every table built from it.

## 2. Unpack the data package

The data package is distributed privately, never through this repository. Unpack
it into the clone so that the default paths resolve:

```
iml/
  data/dataset_final_140pacientes/{train,val,test}/<sex>/<subject>/<region>/*.png
  models/            the 11 files listed in envs/models.sha256
  private/provenance/  index and pivot tables, per-image hashes (identifying)
```

All three are gitignored. To keep them elsewhere, set `IML_DATA`, `IML_MODELS`
and `IML_PRIVATE` before sourcing `env.sh`.

## 3. Build the environments

Requires conda (Miniconda or Anaconda) and an NVIDIA driver; nothing else.

```bash
envs/setup_envs.sh
```

This builds two environments from the lockfiles, with every package pinned to an
exact version and installed without dependency resolution:

| environment | for | lock |
|---|---|---|
| `iml-torch` | everything except the Keras arms of stage 2 | `envs/iml-torch.lock` (torch 2.5.1+cu121 from the PyTorch wheel index) |
| `iml-tf` | the four Keras arms of stage 2 | `envs/iml-tf.lock` (tensorflow 2.21.0 with its CUDA wheels) |

and installs the activation hook that lets TensorFlow find its CUDA libraries.
It ends by checking that each framework sees the GPU. Pass `--force` to rebuild
environments that already exist.

**Ultralytics is pinned at 8.4.32 and the pin is load-bearing**: the runner
relies on this version's optimizer, seeding and logging behaviour.
`check_environment.py` fails if any package differs from its lock.

## 4. Source the environment

```bash
source ./env.sh
export IML_MACHINE=<your name>     # recorded in every result this machine produces
```

`env.sh` sets every path from the clone's location, puts `code/` alone on
`PYTHONPATH` (anything a shell profile added there is dropped), fixes the seed,
enables deterministic cuBLAS, and switches off every runtime download:
Ultralytics reads its weights from `models/`, keeps its settings inside the
clone rather than in your home directory, and does not send usage analytics.

## 5. Verify

```bash
python code/1_data_preprocessing/verify_data.py    # every image present and byte-identical
python code/protocol/check_environment.py          # GPU, driver, CUDA, cuDNN, packages, data, weights
python code/protocol/test_protocol.py              # 23 protocol tests, no GPU
python code/protocol/cv_harness.py --describe      # 117 pool / 23 test, no overlap
```

`check_environment.py` compares the machine against `envs/reference_fingerprint.json`
and fails on any difference in GPU model, NVIDIA driver, CUDA, cuDNN, Python,
any installed package, the dataset digest or any weight file. Do not produce
results on a machine that fails it; report the difference instead.

## 6. Preflight

```bash
python code/6_kfold_cross_validation/preflight.py
```

Trains five epochs on one fold and proves, from what the trainer wrote, that the
named optimizer and learning rate took effect, that the Equation 2 loss was
attached, that the seed and deterministic mode reached Ultralytics, and that
nothing was downloaded. Run it again before every long job.

## Then

Take a unit from `docs/WORK_SPLIT.md`, run it, and commit its directory:

```bash
python code/2_baseline_architecture_comparison/run_comparison.py --arch vgg16
git add results/2_baseline_architecture_comparison/vgg16
git commit -m "stage 2: vgg16"
```

`.gitignore` admits only what a unit needs to be checked and merged — its
summary, fingerprint, per-fold traces, predictions and confusion matrices — and
never weights, raw logs or images.
