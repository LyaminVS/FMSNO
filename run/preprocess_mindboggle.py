"""
Конвертер Mindboggle-101 (размеченные VTK-поверхности) -> NF-формат run_{N}.npz
для кортикальной парцелляции (per-vertex классификация зон DKT).

Один run = одно полушарие одного субъекта. Ключи npz (как ждёт AhmedMLSurfaceDataset
при classification=True -> читает d["pmean"] как целые метки):
* points  : (V, 3) float32 — вершины размеченной поверхности (вход карты);
* normals : (V, 3) float32 — area-weighted вершинные нормали (из треугольников);
* pmean   : (V,)   int64   — метка зоны 0..K-1 (0 = фон / медиальная стена);
* subject, hemi — метаданные.

Источник: <src>/<GROUP>_surfaces/<SUBJECT>/{lh,rh}.labels.DKT31.manual.vtk
(ASCII POLYDATA: POINTS, POLYGONS, POINT_DATA SCALARS "Labels"). Сырые метки идут
с пропусками (напр. 0,2,3,5,...,35); перемапятся в непрерывный диапазон 0..K-1
ЕДИНОЙ картой по всему датасету (0 -> 0), карта сохраняется в label_map.csv, K печатается
(это --out-channels для обучения).

Читается через pyvista (в контейнере vtk.sif). Нормали — как в preprocess_hcp.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pyvista as pv


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted вершинные нормали (аккумуляция нормалей треугольников)."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return (vn / ln).astype(np.float32)


def read_labeled_surface(path: Path):
    """VTK POLYDATA -> (points (V,3) f64, faces (F,3) i64, labels (V,) i64)."""
    m = pv.read(str(path))
    pts = np.asarray(m.points, dtype=np.float64)
    faces = m.faces.reshape(-1, 4)[:, 1:].astype(np.int64)   # треугольники: [3, i, j, k]
    if "Labels" in m.point_data:
        lab = np.asarray(m.point_data["Labels"])
    else:                                                    # запасной вариант: первый скаляр
        key = list(m.point_data.keys())[0]
        lab = np.asarray(m.point_data[key])
    return pts, faces, np.rint(lab).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="корень с *_surfaces/<subj>/*.labels.<label>.manual.vtk")
    ap.add_argument("--out", required=True, help="выходная папка datasets/mindboggle_*")
    ap.add_argument("--label", default="DKT31", choices=["DKT31", "DKT25"])
    ap.add_argument("--hemis", nargs="+", default=["lh", "rh"], choices=["lh", "rh"])
    ap.add_argument("--limit", type=int, default=None, help="только первые N субъектов (тест)")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(src.rglob(f"*.labels.{args.label}.manual.vtk"))
    files = [f for f in files if f.name.split(".")[0] in args.hemis]
    if args.limit:
        keep = sorted({f.parent.name for f in files})[: args.limit]
        files = [f for f in files if f.parent.name in keep]
    if not files:
        raise FileNotFoundError(f"нет *.labels.{args.label}.manual.vtk под {src}")

    # ---- проход 1: читаем всё, кэшируем, собираем глобальный набор меток ----
    cache = []
    global_labels: set[int] = set()
    skipped = 0
    for f in files:
        hemi = f.name.split(".")[0]
        subj = f.parent.name
        try:
            pts, faces, lab = read_labeled_surface(f)
        except Exception as e:  # noqa: BLE001
            print(f"[ERR] {subj}.{hemi}: {e}")
            skipped += 1
            continue
        nrm = vertex_normals(pts, faces)
        cache.append({"subject": subj, "hemi": hemi,
                      "points": pts.astype(np.float32), "normals": nrm, "lab": lab})
        global_labels.update(int(x) for x in np.unique(lab))
        if len(cache) % 40 == 0:
            print(f"[read {len(cache)}] last {subj}.{hemi}")

    # ---- единая карта меток raw -> 0..K-1 (сортированные; фон 0 -> 0) ----
    uniq = sorted(global_labels)
    remap = {v: i for i, v in enumerate(uniq)}
    K = len(uniq)
    lut = np.zeros(max(uniq) + 1, dtype=np.int64)
    for v, i in remap.items():
        lut[v] = i
    with open(out / "label_map.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["raw_label", "class_idx"])
        for v in uniq:
            w.writerow([v, remap[v]])

    # ---- проход 2: перемап + запись npz ----
    manifest = []
    for run_id, c in enumerate(cache):
        pmean = lut[c["lab"]]                          # (V,) int64 в 0..K-1
        np.savez(
            out / f"run_{run_id}.npz",
            points=c["points"], normals=c["normals"], pmean=pmean,
            subject=c["subject"], hemi=c["hemi"],
        )
        manifest.append((run_id, c["subject"], c["hemi"], c["points"].shape[0]))

    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "subject", "hemi", "n_points"])
        w.writerows(manifest)

    npts = [m[3] for m in manifest]
    print(f"DONE runs={len(manifest)} skipped={skipped} label={args.label} "
          f"| K classes={K} (0=фон + {K-1} зон) -> --out-channels {K} "
          f"| n_points min/med/max={min(npts)}/{int(np.median(npts))}/{max(npts)}")


if __name__ == "__main__":
    main()
