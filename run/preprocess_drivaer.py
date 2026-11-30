"""DrivAerNet++ поверхностные меши -> npz (points/normals + Cd), voxel 0.05, без OT.

Вход: STL ИЛИ ++ pressure VTK (берём геометрию через pv.read().points;
поле давления по умолчанию игнорируем --- цель Cd. С --with-pressure переносим `p`
на прорежённые точки [KDTree-ближайший] и пишем ключ `pmean` для field-обучения
[train.py --field pmean], совместимо с AhmedMLSurfaceDataset). Прореживание/нормали дословно из OTNO
`drivaernet/otno/ot_downsample.py`: pyvista -> open3d voxel_down_sample(voxel) ->
estimate_normals(KDTreeSearchParamHybrid, radius=2*voxel, max_nn=30). Cd из
++ CSV (колонки ID/Drag_Value).

++ VTK лежат по семействам (F_D/E_S/F_S/N_S) в подпапках, имена ..._NNNN.vtk.
Матчинг по ПОЛНОМУ имени файла (stem) к CSV ID --- иначе номера разных семейств
коллизят. Раны нумеруются сквозняком run_0..N (уникально), пишется manifest.csv
(run -> design -> cd). NF (DrivAerCdDataset) и OT (compute_ot_drivaer) читают run_{i}.npz.

Запуск (Windows, дефолты уже под datasets\PressureVTK):
    python run\preprocess_drivaer.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv
import open3d as o3d

_BASE = r"C:\Users\vasilii\Documents\NormalizingFlowsNO\datasets"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stl-root", default=rf"{_BASE}\PressureVTK",
                   help="корень с мешами (рекурсивно); ++ VTK или STL")
    p.add_argument("--cd-csv", default=rf"{_BASE}\DrivAerNetPlusPlus_Cd_8k_Updated.csv")
    p.add_argument("--out", default=rf"{_BASE}\drivaer_ds")
    p.add_argument("--voxel", type=float, default=0.05)
    p.add_argument("--glob", default="*.vtk", help="маска входных мешей: ++ VTK='*.vtk'; STL='*.stl'")
    p.add_argument("--with-pressure", action="store_true",
                   help="также прореживать поле давления point_data[--field] -> ключ pmean "
                        "(для field-обучения train.py --field pmean; STL без давления не подойдут)")
    p.add_argument("--field", default="p",
                   help="имя поля давления в point_data VTK (по умолч. p; только с --with-pressure)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="только проверка: сколько VTK, у всех ли есть Cd, чего не хватает (без прореживания)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cd = pd.read_csv(args.cd_csv)
    # матчим по ПОЛНОМУ имени дизайна (не по номеру) -> без коллизий между семействами
    cd_map = {str(i).strip(): float(v) for i, v in zip(cd["ID"], cd["Drag_Value"])}

    files = sorted(Path(args.stl_root).rglob(args.glob), key=lambda f: f.stem)
    matched = [f for f in files if f.stem in cd_map]
    print(f"{len(files)} мешей ({args.glob}) | с Cd в csv: {len(matched)} | "
          f"без Cd пропущено: {len(files) - len(matched)}", flush=True)
    if not matched:
        print("  НИ ОДНО имя не совпало с CSV ID.")
        print("  примеры файлов :", [f.stem for f in files[:3]])
        print("  примеры CSV ID :", list(cd_map)[:3])
        return

    manifest = []
    done = 0
    for rid, f in enumerate(matched):
        dst = out / f"run_{rid}.npz"
        manifest.append((rid, f.stem, cd_map[f.stem]))
        if dst.exists() and not args.overwrite:
            done += 1
            continue

        # ---- как в OTNO ot_downsample.py (voxel + нормали) ----
        mesh = pv.read(str(f))
        vertices = np.asarray(mesh.points)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices)
        down = pcd.voxel_down_sample(args.voxel)
        down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=args.voxel * 2, max_nn=30))
        pts = np.asarray(down.points, dtype=np.float32)
        nrm = np.asarray(down.normals, dtype=np.float32)
        # -------------------------------------------------------

        extra = {}
        if args.with_pressure:
            if args.field not in mesh.point_data:
                raise KeyError(f"{f.name}: нет поля '{args.field}' в point_data "
                               f"(есть: {list(mesh.point_data.keys())})")
            # переносим давление исходных узлов на прорежённые точки: ближайший узел (KDTree)
            from scipy.spatial import cKDTree
            p_full = np.asarray(mesh.point_data[args.field], dtype=np.float32)
            _, idx = cKDTree(vertices).query(pts, k=1)
            extra["pmean"] = p_full[idx].astype(np.float32)  # ключ pmean -> AhmedMLSurfaceDataset

        np.savez(dst, points=pts, normals=nrm, cd=np.float32(cd_map[f.stem]), **extra)
        done += 1
        if rid % 200 == 0:
            print(f"  {rid:5d}/{len(matched)}  {f.stem}  pts={len(pts)}  Cd={cd_map[f.stem]:.4f}", flush=True)

    pd.DataFrame(manifest, columns=["run", "design", "cd"]).to_csv(out / "manifest.csv", index=False)
    print(f"готово: {done}/{len(matched)} -> {out}  (+ manifest.csv)", flush=True)


if __name__ == "__main__":
    main()
