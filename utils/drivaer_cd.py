"""DrivAerNet surface dataset for scalar drag Cd (NF Cd-head).

Reads voxel-downsampled ``run_{id}.npz`` (points/normals/cd) from
``run/preprocess_drivaer.py``. Coords are centered+scaled to the unit ball (normals
are directions, unchanged). Target is the scalar Cd (physical; global normalization is
done in the trainer). Mirrors utils/ahmedml_surface.py but with a scalar target.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def _normalize_coords(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(centered, axis=1).max()
    return centered / scale if scale > 0 else centered


def build_run_index(dataset_root) -> dict:
    roots = dataset_root if isinstance(dataset_root, (list, tuple)) else [dataset_root]
    index: dict[int, Path] = {}
    for root in roots:
        for f in sorted(Path(root).glob("run_*.npz")):
            try:
                r = int(f.stem.split("_")[-1])
            except ValueError:
                continue
            index.setdefault(r, f)
    return index


def discover_runs(dataset_root) -> List[int]:
    return sorted(build_run_index(dataset_root))


class DrivAerCdDataset(Dataset):
    def __init__(self, runs: Optional[List[int]] = None,
                 dataset_root="datasets/drivaer_ds", cache: bool = True):
        self._index = build_run_index(dataset_root)
        self.runs = runs if runs is not None else sorted(self._index)
        missing = [r for r in self.runs if r not in self._index]
        if missing:
            raise FileNotFoundError(f"runs without run_*.npz: {missing[:10]}")
        if not self.runs:
            raise FileNotFoundError(f"no run_*.npz under {dataset_root}")
        self.cache = cache
        self._c: dict[int, dict] = {}

    def __len__(self) -> int:
        return len(self.runs)

    def _read(self, run: int) -> dict:
        if self.cache and run in self._c:
            return self._c[run]
        d = np.load(self._index[run])
        rec = {"points": np.asarray(d["points"], dtype=np.float32),
               "normals": np.asarray(d["normals"], dtype=np.float32),
               "cd": np.float32(d["cd"])}
        if self.cache:
            self._c[run] = rec
        return rec

    def __getitem__(self, idx: int) -> dict:
        run = self.runs[idx]
        rec = self._read(run)
        return {
            "vertices": torch.from_numpy(_normalize_coords(rec["points"])),
            "normals": torch.from_numpy(rec["normals"].copy()),
            "cd": torch.tensor(float(rec["cd"])),
            "run": run,
        }
