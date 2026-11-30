"""FULL-RES DrivAerNet++ field npz (БЕЗ воксельного прореживания) для test-eval.

Читает сырые PressureVTK меши тест-набора -> run_{i}.npz {points, normals, pmean}
+ test_ids.txt + manifest.csv. Точки/давление берём КАК ЕСТЬ (mesh.points,
point_data[field]); нормали computed (pyvista). Формат совместим с
AhmedMLSurfaceDataset / run.eval_field_test.

Запуск (в контейнере на ironman, где лежит PressureVTK):
    python -m run.preprocess_drivaer_fullres \
      --vtk-root /mnt/data/vliamin/drivaernet_full/PressureVTK \
      --test-ids /mnt/data/vliamin/drivaernet_full/drivaer_splits/test_design_ids.txt \
      --out /workspace/datasets/drivaer_field_fullres --field p
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description="full-res DrivAerNet++ field npz для test-eval")
    p.add_argument("--vtk-root", required=True, help="корень PressureVTK (рекурсивно *.vtk)")
    p.add_argument("--test-ids", default=None,
                   help="файл имён дизайнов (по строке); без него — ВСЕ VTK под --vtk-root")
    p.add_argument("--out", required=True, help="выходной dir датасета")
    p.add_argument("--field", default="p", help="имя поля давления в VTK (point/cell data)")
    p.add_argument("--voxel", type=float, default=0.0066,
                   help="для radius нормалей (radius=voxel*2, max_nn=30) — как в preprocess_drivaer")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    import pyvista as pv
    import open3d as o3d

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"индексирую VTK под {a.vtk_root} ...", flush=True)
    vtk = {f.stem: f for f in Path(a.vtk_root).rglob("*.vtk")}
    print(f"найдено VTK: {len(vtk)}", flush=True)
    if a.test_ids:
        designs = [l.strip() for l in open(a.test_ids) if l.strip()]
    else:
        designs = sorted(vtk.keys())     # ВСЕ меши
    if a.limit:
        designs = designs[: a.limit]
    print(f"дизайнов к обработке: {len(designs)}", flush=True)

    ids, manifest, miss = [], ["run,design,npoints"], 0
    for i, d in enumerate(designs):
        f = vtk.get(d)
        if f is None:
            miss += 1
            print(f"  ПРОПУСК (нет VTK): {d}", flush=True)
            continue
        mesh = pv.read(str(f))
        if a.field not in mesh.point_data:
            mesh = mesh.cell_data_to_point_data()      # давление в cell_data -> point
        pm = np.asarray(mesh.point_data[a.field], dtype=np.float32).reshape(-1)
        pts = np.asarray(mesh.points, dtype=np.float32)
        # нормали 1-в-1 как в preprocess_drivaer.py: open3d, БЕЗ ориентации (произвольный знак)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=a.voxel * 2, max_nn=30))
        nrm = np.asarray(pcd.normals, dtype=np.float32)
        np.savez(out / f"run_{i}.npz", points=pts, normals=nrm, pmean=pm)
        ids.append(i)
        manifest.append(f"{i},{d},{len(pts)}")
        if (i + 1) % 50 == 0 or i == len(designs) - 1:
            print(f"  {i + 1}/{len(designs)} | {d} pts={len(pts)}", flush=True)

    (out / "test_ids.txt").write_text("\n".join(str(i) for i in ids) + "\n")
    (out / "manifest.csv").write_text("\n".join(manifest) + "\n")
    print(f"готово: {len(ids)} мешей -> {out} (пропущено {miss})", flush=True)


if __name__ == "__main__":
    main()
