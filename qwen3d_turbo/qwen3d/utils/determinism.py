"""Bit-repeatable inference, on by default: cfg.INFERENCE.DETERMINISTIC (True; train.py sets it False when it trains).
Off for speed: INFERENCE.DETERMINISTIC False, or env QWEN3D_DETERMINISTIC=0 (it costs about 3% per query on the plain
path and 7% with prepare_scene, no memory).

Without it, torch_scatter.scatter_mean (the voxel and segment pooling) adds with GPU atomics, so the order of the float
sums changes from run to run and with it a few top-1 answers in a hundred. The switch is turned on when the model is
built (Qwen3D.from_config): deterministic algorithms, which also cover scatter_mean (torch_scatter 2.1 sums with torch's
own scatter_add_), cuDNN without autotuning, a fixed cuBLAS workspace, and seeds as a safeguard (eval draws no random
numbers). It holds for the whole process. The same input then gives the same bits on the same GPU type and software.
"""
import os
import random

import numpy as np
import torch


def enabled(cfg):
    return bool(cfg.INFERENCE.DETERMINISTIC) and os.environ.get('QWEN3D_DETERMINISTIC') != '0'


def enable(seed=0):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # read when cuBLAS first gets a workspace: before any matmul
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
