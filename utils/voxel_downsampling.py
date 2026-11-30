"""Воксельное прореживание поверхности AhmedML (детерминированное, как в OTNO).

Каждый boundary_{run}.vtp прореживается в один npz с точками-центроидами вокселей
(voxel=0.0066 на нормированных координатах), площадно-взвешенными нормалями и
полем pMean. Партиция вокселей идентична OTNO-варианту, поэтому точки совпадают.

Воксельное прореживание полностью детерминированно (никакого random/seed):
один воксель -> одна точка, результат воспроизводим.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from config.config import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_VOXEL_SIZE,
    PRESSURE_FIELD,
    RUN_DIR_TEMPLATE,
)


def voxel_downsample_surface(pts, normals, press, area, voxel):
    """Свернуть каждый воксель в одну точку: центроид координат, площадно-взвешенные
    нормаль и давление, суммарная площадь. Воксели — floor(norm/voxel) на
    нормированных координатах (center=mean, scale=max|x-center|), как в OTNO."""
    pts = np.asarray(pts, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    press = np.asarray(press, dtype=np.float64).reshape(-1)
    area = np.asarray(area, dtype=np.float64)

    center = pts.mean(axis=0, keepdims=True)
    scale = max(float(np.abs(pts - center).max()), 1e-6)
    norm = (pts - center) / scale
    keys = np.floor(norm / voxel).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    nv = int(inv.max()) + 1

    cnt = np.bincount(inv, minlength=nv).astype(np.float64)
    w = np.maximum(np.bincount(inv, weights=area, minlength=nv), 1e-30)
    pos = np.stack([np.bincount(inv, weights=norm[:, k], minlength=nv) for k in range(3)], axis=1) / cnt[:, None]
    nrm = np.stack([np.bincount(inv, weights=area * normals[:, k], minlength=nv) for k in range(3)], axis=1)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    pmean = np.bincount(inv, weights=area * press, minlength=nv) / w
    points = pos * scale + center                      # physical centroids (match OTNO)
    return (points.astype(np.float32), nrm.astype(np.float32), pmean.astype(np.float32),
            w.astype(np.float32), np.float32(scale), center.astype(np.float32))


def load_boundary_mesh(vtp_path, field=PRESSURE_FIELD):
    """points(f64), point pMean, point normals, per-point area — как в OTNO."""
    import pyvista as pv

    mesh = pv.read(str(vtp_path)).triangulate()
    mesh = mesh.compute_normals(cell_normals=False, point_normals=True, inplace=True)
    pts = np.asarray(mesh.points, dtype=np.float64)
    press = np.asarray(mesh.cell_data_to_point_data().point_data[field], dtype=np.float64).reshape(-1)
    normals = np.asarray(mesh.point_data["Normals"], dtype=np.float64)
    sized = mesh.compute_cell_sizes(area=True, volume=False, length=False)
    ca = np.asarray(sized.cell_data["Area"], dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 4)[:, 1:4]
    area = np.zeros(mesh.n_points, dtype=np.float64)
    np.add.at(area, f.ravel(), np.repeat(ca / 3.0, 3))
    return pts, press, normals, area


def downsampled_path(run, dest_root) -> Path:
    return Path(dest_root) / f"run_{run}.npz"


def downsample_run(run, src_root=DEFAULT_DATASET_ROOT, dest_root="datasets/ahmedml_ds",
                   voxel=DEFAULT_VOXEL_SIZE, overwrite=False) -> Path:
    out = downsampled_path(run, dest_root)
    if out.exists() and not overwrite:
        return out
    vtp = Path(src_root) / RUN_DIR_TEMPLATE.format(run=run) / f"boundary_{run}.vtp"
    if not vtp.is_file():
        raise FileNotFoundError(f"boundary not found: {vtp}")
    pts, press, normals, area = load_boundary_mesh(vtp)
    points, nrm, pmean, w, scale, center = voxel_downsample_surface(pts, normals, press, area, voxel)
    Path(dest_root).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, points=points, normals=nrm, pmean=pmean, area=w,
                        scale=scale, center=center)
    return out
