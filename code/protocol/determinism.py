"""Seeds and deterministic kernels, one function per framework.

The same seed has to reach every source of randomness a run touches, or two
machines with identical hardware still produce different numbers:

  * Python, NumPy and the framework's own generators;
  * the data loader's shuffle and its worker processes;
  * GPU kernels that are nondeterministic by default (cuBLAS workspace
    reductions, cuDNN algorithm autotuning, atomic-add backward passes).

Ultralytics runs are covered by passing `seed` and `deterministic=True` to
`model.train` (see `protocol.runner`), which calls its own `init_seeds`. The
stand-alone arms of stage 2 call the functions here.

Each framework is imported inside its function: this module is shared by the
torch and TensorFlow environments, and neither has the other installed.
"""

from __future__ import annotations

import os
import random
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


def seed_torch(seed: int) -> "torch.Generator":
    """Seed torch and make its kernels deterministic. Returns a seeded generator
    for `DataLoader(generator=...)`, whose shuffle order otherwise draws from the
    global generator and so depends on everything that ran before it."""
    # Must be in the environment before cuBLAS initialises; env.sh sets it too.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """`DataLoader(worker_init_fn=...)`: derive each worker's NumPy and Python
    seeds from the torch seed the loader assigned it."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def seed_tensorflow(seed: int) -> None:
    """Seed TensorFlow/Keras and make its ops deterministic.

    `enable_op_determinism` makes TensorFlow raise on any GPU op that has no
    deterministic implementation, rather than silently running a
    nondeterministic one.
    """
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)   # Python, NumPy and TensorFlow
    tf.config.experimental.enable_op_determinism()
