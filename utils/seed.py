"""Единый сид для всех источников случайности (Python, NumPy, PyTorch)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Зафиксировать сид для random / numpy / torch (CPU и CUDA).

    Parameters
    ----------
    seed : int
        Значение сида.
    deterministic : bool
        Включить детерминированные алгоритмы cuDNN (медленнее, но воспроизводимо).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seeded_generator(seed: int) -> torch.Generator:
    """torch.Generator с фиксированным сидом (например, для DataLoader shuffle)."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
