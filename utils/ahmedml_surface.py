"""
Dataset для поверхностных данных AhmedML (boundary_{run}.vtp).

Поле давления ``pMean`` хранится в ``cell_data``, поэтому в качестве точек берём
центры ячеек, а целевое поле — соответствующие значения ``pMean`` по ячейкам.

Каждый образец:
* ``vertices`` : (N, 3) — координаты центров ячеек (центрированы и масштабированы
  в единичный шар, чтобы согласоваться с целевой сферой CNF);
* ``normals``  : (N, 3) — единичные нормали ячеек (считаются из геометрии);
* ``target``   : (N, 1) — стандартизованное поле ``pMean``;
* ``target_mean`` / ``target_std`` — статистики для денормализации;
* ``run`` : int.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from config.config import DEFAULT_DS_ROOT, PRESSURE_FIELD


def _as_root_list(dataset_root) -> List[Path]:
    """Нормализовать один корень или список корней в список Path."""
    if isinstance(dataset_root, (str, Path)):
        return [Path(dataset_root)]
    return [Path(r) for r in dataset_root]


def build_run_index(dataset_root=DEFAULT_DS_ROOT) -> "dict[int, Path]":
    """Карта ``run -> путь run_{run}.npz`` (воксельно-прореженные файлы) по одному
    корню или списку корней. При дублях run id побеждает первый встреченный корень."""
    index: dict[int, Path] = {}
    for root in _as_root_list(dataset_root):
        if not root.exists():
            continue
        for f in sorted(root.glob("run_*.npz")):
            try:
                run = int(f.stem.split("_")[-1])
            except ValueError:
                continue
            if run not in index:
                index[run] = f
    return index


def discover_runs(dataset_root: Path | str = DEFAULT_DS_ROOT) -> List[int]:
    """Найти раны с прореженным файлом run_{run}.npz (по одному или нескольким корням)."""
    return sorted(build_run_index(dataset_root))


def _normalize_coords(points: np.ndarray) -> np.ndarray:
    """Центрировать и масштабировать точки в единичный шар (max ||x|| = 1)."""
    centered = points - points.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(centered, axis=1).max()
    if scale > 0:
        centered = centered / scale
    return centered


def compute_global_coord_norm(dataset_root, runs) -> tuple:
    """Global шар-нормировка ПО TRAIN: один сдвиг (пул-среднее по всем точкам train)
    и один масштаб (макс. радиус от этого центра). Сохраняет относительные размеры
    образцов (в отличие от пер-сэмпл), но геометрия не искажается (изотропно).

    Возвращает (shift (D,) float32, scale float)."""
    index = build_run_index(dataset_root)
    total = None
    count = 0
    for r in runs:                                   # проход 1: пул-среднее
        p = np.load(index[r])["points"].astype(np.float64)
        s = p.sum(axis=0)
        total = s if total is None else total + s
        count += p.shape[0]
    shift = (total / max(count, 1)).astype(np.float32)
    scale = 0.0
    for r in runs:                                   # проход 2: макс. радиус
        p = np.load(index[r])["points"].astype(np.float32)
        rad = np.linalg.norm(p - shift, axis=1).max()
        scale = max(scale, float(rad))
    return shift, (scale if scale > 0 else 1.0)


def compute_global_target_norm(dataset_root, runs, field: str = "pmean") -> tuple:
    """Global стандартизация таргета ПО TRAIN: один mean и один std по пулу всех точек всех
    train-форм (как p_mean/p_std в train_otno_local). На тесте те же константы -> никакой
    информации о тестовой форме. Возвращает (mean float, std float)."""
    index = build_run_index(dataset_root)
    parts = [np.load(index[r])[field].astype(np.float64).reshape(-1) for r in runs]
    allp = np.concatenate(parts)
    return float(allp.mean()), float(max(allp.std(), 1e-6))


class AhmedMLSurfaceDataset(Dataset):
    """Поверхностный AhmedML: центры ячеек + поле ``pMean``.

    Parameters
    ----------
    runs : list[int], optional
        Список ранов. По умолчанию — все найденные в ``dataset_root``.
    dataset_root : Path | str | list, optional
        Один корень или **список корней** (раны могут лежать в разных местах,
        напр. Kaggle part-1/2/3 с разными путями монтирования).
    n_points : int, optional
        Число точек на образец (случайная подвыборка). ``None`` — все точки.
    field : str
        Имя целевого поля в ``cell_data`` (по умолчанию ``pMean``).
    seed : int
        Сид подвыборки.
    cache_mode : {"subsampled", "full", "none"}
        * ``"subsampled"`` — кэшировать только подвыборку ``n_points`` (мало RAM,
          фиксированные точки между эпохами). По умолчанию.
        * ``"full"`` — кэшировать полные массивы ячеек (свежая подвыборка каждую
          эпоху, но ~31 МБ/ран RAM).
        * ``"none"`` — не кэшировать (перечитывать vtp каждый раз; медленно).
    """

    def __init__(
        self,
        runs: Optional[List[int]] = None,
        dataset_root=DEFAULT_DS_ROOT,
        n_points: Optional[int] = None,
        field: str = PRESSURE_FIELD,
        seed: int = 0,
        cache_mode: str = "subsampled",
        preload_device: Optional[str] = None,
        classification: bool = False,
        coord_norm: str = "per_sample",
        coord_shift: Optional[np.ndarray] = None,
        coord_scale: Optional[float] = None,
        target_norm: str = "per_sample",
        target_mean: Optional[float] = None,
        target_std: Optional[float] = None,
    ):
        if cache_mode not in {"subsampled", "full", "none"}:
            raise ValueError("cache_mode must be 'subsampled', 'full' or 'none'")
        if coord_norm not in {"per_sample", "global"}:
            raise ValueError("coord_norm must be 'per_sample' or 'global'")
        if coord_norm == "global" and (coord_shift is None or coord_scale is None):
            raise ValueError("coord_norm='global' requires coord_shift и coord_scale (по train)")
        self.coord_norm = coord_norm
        self.coord_shift = None if coord_shift is None else np.asarray(coord_shift, dtype=np.float32)
        self.coord_scale = coord_scale
        if target_norm not in {"per_sample", "global"}:
            raise ValueError("target_norm must be 'per_sample' or 'global'")
        if target_norm == "global" and (target_mean is None or target_std is None):
            raise ValueError("target_norm='global' requires target_mean и target_std (по train)")
        self.target_norm = target_norm
        self.target_mean = None if target_mean is None else float(target_mean)
        self.target_std = None if target_std is None else float(target_std)
        self._run_index = build_run_index(dataset_root)
        self.runs = runs if runs is not None else sorted(self._run_index)
        missing = [r for r in self.runs if r not in self._run_index]
        if missing:
            raise FileNotFoundError(
                f"Runs without run_*.npz under given root(s): {missing[:10]}"
                f"{'...' if len(missing) > 10 else ''}"
            )
        if not self.runs:
            raise FileNotFoundError(
                f"No voxel-downsampled run_*.npz found under {dataset_root}. "
                "Build via `python -m run.downsample_boundaries --start 1 --end 500`."
            )
        self.n_points = n_points
        self.field = field
        self.seed = seed
        self.cache_mode = cache_mode
        self.classification = classification
        self._cache: dict[int, dict] = {}
        # Предзагрузка: посчитать ВСЕ образцы (нормализация координат + стандартизация
        # target — раз, а не каждую эпоху) и держать тензоры на GPU. Убирает стойлы
        # загрузки npz/H2D-передачи. Датасет мал (ShapeNet ~500 машин) -> влезает в VRAM.
        self._preloaded: Optional[List[dict]] = None
        if preload_device is not None:
            self._preloaded = [self._make_sample(i, device=preload_device)
                               for i in range(len(self.runs))]

    def __len__(self) -> int:
        return len(self.runs)

    def _npz_path(self, run: int) -> Path:
        return self._run_index[run]

    def _read_full(self, run: int) -> dict:
        """Прочитать воксельно-прореженные массивы (points, normals, target=pMean) из npz."""
        d = np.load(self._npz_path(run))
        return {
            "points": np.asarray(d["points"], dtype=np.float32),
            "normals": np.asarray(d["normals"], dtype=np.float32),
            "target": np.asarray(d["pmean"], dtype=np.float32).reshape(-1),
        }

    def _subsample(self, record: dict, idx: int) -> dict:
        """Без random: точки уже зафиксированы воксельным прореживанием (детерминированно)."""
        return record

    def _get_record(self, run: int, idx: int) -> dict:
        """Вернуть подвыборку массивов для рана с учётом режима кэширования."""
        if self.cache_mode == "subsampled":
            # Кэшируем уже подвыборенные массивы (мало RAM, фикс. точки).
            if run not in self._cache:
                self._cache[run] = self._subsample(self._read_full(run), idx)
            return self._cache[run]
        if self.cache_mode == "full":
            # Кэшируем полные массивы, подвыборка свежая каждый вызов.
            if run not in self._cache:
                self._cache[run] = self._read_full(run)
            return self._subsample(self._cache[run], idx)
        # none: ничего не кэшируем.
        return self._subsample(self._read_full(run), idx)

    def _make_sample(self, idx: int, device: Optional[str] = None) -> dict:
        run = self.runs[idx]
        record = self._get_record(run, idx)
        points = record["points"]
        normals = record["normals"]
        target = record["target"]

        # Координаты центрируем/масштабируем; нормали — направления, остаются
        # единичными (изотропный сдвиг+масштаб не меняет направление нормали).
        if self.coord_norm == "global":
            coords = ((points - self.coord_shift) / self.coord_scale).astype(np.float32)
        else:
            coords = _normalize_coords(points)

        if self.classification:
            # Парцелляция: target — целые метки зон, НЕ стандартизуем (mean/std = 0/1,
            # чтобы денормализация вниз по коду была тождественной).
            t_mean, t_std = 0.0, 1.0
            target_t = torch.from_numpy(target.astype(np.int64)).unsqueeze(-1)  # (N, 1) long
        elif self.target_norm == "global":
            # Глобальные train-статистики: на тесте ничего из ground truth формы не используется.
            t_mean, t_std = self.target_mean, self.target_std
            target_t = torch.from_numpy(((target - t_mean) / t_std).astype(np.float32)).unsqueeze(-1)
        else:
            t_mean = float(target.mean())
            t_std = float(target.std()) or 1.0
            target_t = torch.from_numpy((target - t_mean) / t_std).unsqueeze(-1)  # (N, 1) float

        sample = {
            "vertices": torch.from_numpy(coords),  # (N, 3) физ. координаты
            "normals": torch.from_numpy(normals.copy()),  # (N, 3) единичные нормали
            "target": target_t,
            "target_mean": torch.tensor(t_mean),
            "target_std": torch.tensor(t_std),
            "run": run,
        }
        if device is not None:
            sample = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in sample.items()}
        return sample

    def __getitem__(self, idx: int) -> dict:
        if self._preloaded is not None:
            return self._preloaded[idx]   # готовые тензоры на GPU
        return self._make_sample(idx)
