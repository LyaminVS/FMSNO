"""AhmedML boundary_{run}.vtp -> ПОЛНОРАЗРЕШАЮЩИЙ npz (БЕЗ voxel-прореживания).

Для timing-бенчмарка NF на непрорежённом меше (~1.1M точек): показать, что с ростом N
overhead CNF-карты амортизируется и NF по скорости сравнивается с OTNO.

Переиспользует load_boundary_mesh из utils.voxel_downsampling (VTP -> триангуляция ->
точки/нормали/pMean/площади), но НЕ вызывает voxel_downsample_surface. Схема npz та же,
что у прорежённых (points/normals/pmean/area/scale/center) -> AhmedMLSurfaceDataset читает
как есть (--field pmean).

Структура источника: <src-root>/run_{N}/boundary_{N}.vtp (как в OTNO/AhmedML).

Запуск:
    python run/preprocess_ahmedml_full.py --src-root datasets/ahmedml_boundaries \
        --dest-root datasets/ahmedml_full_ds --runs 1-10
"""
import argparse
from pathlib import Path

import numpy as np

from utils.voxel_downsampling import load_boundary_mesh


def parse_runs(spec):
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if "-" in tok:
            a, b = tok.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif tok:
            out.append(int(tok))
    return out


def main():
    p = argparse.ArgumentParser(description="AhmedML VTP -> full-res npz (no voxel downsampling).")
    p.add_argument("--src-root", default="datasets/ahmedml_boundaries",
                   help="корень с run_{N}/boundary_{N}.vtp")
    p.add_argument("--dest-root", default="datasets/ahmedml_full_ds")
    p.add_argument("--runs", required=True, help="напр. 1-10 или 1,2,3 или 7")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    dest = Path(args.dest_root)
    dest.mkdir(parents=True, exist_ok=True)
    runs = parse_runs(args.runs)
    print(f"{len(runs)} ранов -> {dest} (full-res, без voxel)", flush=True)

    done = 0
    for run in runs:
        out = dest / f"run_{run}.npz"
        if out.exists() and not args.overwrite:
            done += 1
            continue
        vtp = Path(args.src_root) / f"run_{run}" / f"boundary_{run}.vtp"
        if not vtp.is_file():
            print(f"  ПРОПУСК run_{run}: нет {vtp}", flush=True)
            continue
        pts, press, normals, area = load_boundary_mesh(vtp)
        center = pts.mean(axis=0, keepdims=True)
        scale = max(float(np.abs(pts - center).max()), 1e-6)
        np.savez_compressed(
            out,
            points=pts.astype(np.float32), normals=normals.astype(np.float32),
            pmean=press.astype(np.float32), area=area.astype(np.float32),
            scale=np.float32(scale), center=center.astype(np.float32))
        done += 1
        print(f"  run_{run}: {len(pts)} точек -> {out.name}", flush=True)
    print(f"готово: {done}/{len(runs)} -> {dest}", flush=True)


if __name__ == "__main__":
    main()
