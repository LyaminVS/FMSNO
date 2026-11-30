"""ShapeNet-Car -> NF npz (точная копия обработки данных OTNO для честного сравнения).

Источник: OTNO `shapenet/otno/ot_datamodule.py`. Воспроизводим дословно:
watertight `mesh_{NNN}.ply` (open3d, 3586 вершин) + `compute_vertex_normals`,
давление `press_{NNN}.npy` (3682) -> `concat(press[0:16], press[112:])` = 3586.
Сохраняем в формат NF (`run_{id}.npz`: points/normals/pmean) -> читается
`AhmedMLSurfaceDataset` без изменений.

    python -m run.preprocess_shapenet --src datasets/ShapeNet-Car --out datasets/shapenet_ds
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def read_indices(file_path):
    with open(file_path, "r") as f:
        return [line.strip() for line in f if line.strip().isdigit()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="datasets/ShapeNet-Car", help="папка с data/ и watertight_meshes.txt")
    p.add_argument("--out", default="datasets/shapenet_ds")
    args = p.parse_args()
    src = Path(args.src)
    data = src / "data"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ids = read_indices(src / "watertight_meshes.txt")
    print(f"{len(ids)} cars -> {out}")
    for k, idx in enumerate(ids):
        mesh = o3d.io.read_triangle_mesh(str(data / f"mesh_{idx.zfill(3)}.ply"))
        pts = np.asarray(mesh.vertices, dtype=np.float32)
        mesh.compute_vertex_normals()
        nrm = np.asarray(mesh.vertex_normals, dtype=np.float32)
        press = np.load(data / f"press_{idx.zfill(3)}.npy")
        press = np.concatenate((press[0:16], press[112:]), axis=0).astype(np.float32)
        assert pts.shape[0] == nrm.shape[0] == press.shape[0], (idx, pts.shape, nrm.shape, press.shape)
        np.savez(out / f"run_{int(idx)}.npz", points=pts, normals=nrm, pmean=press)
        if k % 100 == 0:
            print(f"  {k:4d}  car {idx}  pts={pts.shape[0]}  p[min,max]=[{press.min():.1f},{press.max():.1f}]")
    print("done")


if __name__ == "__main__":
    main()
