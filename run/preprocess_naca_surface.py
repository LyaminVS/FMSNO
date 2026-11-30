"""
Конвертер Geo-FNO airfoil (NACA_Cylinder_{X,Y,Q}.npy) -> NF-формат run_{N}.npz
для 1D surface-задачи: предсказание поля на контуре (radial=0) аэропрофиля.

Один run = один сэмпл. Контур = срез radial-индекса 0: 221 точка на замкнутой
1D-кривой (топологически окружность; C-grid → профиль + след-разрез).

Ключи npz (как ждёт AhmedMLSurfaceDataset -> points/normals/pmean; но здесь 2D):
* points  : (221, 2) float32 — координаты контура (X,Y при radial=0);
* normals : (221, 2) float32 — 2D-нормали контура (перп. касательной, из соседей);
* pmean   : (221,)   float32 — целевое поле = Q[:,comp,:,0] (по умолч. comp=4, как Geo-FNO).

Источник Q — сжимаемый вектор (ρ, ρu, ρv, ρw, ρE). Для чистого давления/Cp можно
позже посчитать p=(γ-1)(ρE-½ρ|v|²); пока берём компоненту comp (паритет с Geo-FNO).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def curve_normals(pts: np.ndarray) -> np.ndarray:
    """2D-нормали замкнутого контура (перп. центральной касательной по соседям)."""
    prev = np.roll(pts, 1, axis=0)
    nxt = np.roll(pts, -1, axis=0)
    tang = nxt - prev                      # касательная (N,2)
    nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)  # перп.
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return (nrm / ln).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="папка с NACA_Cylinder_{X,Y,Q}.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--comp", type=int, default=4, help="компонента Q как таргет (Geo-FNO=4)")
    ap.add_argument("--radial", type=int, default=0, help="радиальный индекс (0 = поверхность)")
    ap.add_argument("--limit", type=int, default=None, help="только первые N сэмплов (тест)")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X = np.load(src / "NACA_Cylinder_X.npy")           # (S,221,51)
    Y = np.load(src / "NACA_Cylinder_Y.npy")
    Q = np.load(src / "NACA_Cylinder_Q.npy")           # (S,5,221,51)
    S = X.shape[0]
    if args.limit:
        S = min(S, args.limit)
    print(f"X{X.shape} Y{Y.shape} Q{Q.shape} | samples={S} comp={args.comp} radial={args.radial}")

    r = args.radial
    manifest = []
    for i in range(S):
        pts = np.stack([X[i, :, r], Y[i, :, r]], axis=1).astype(np.float32)  # (221,2)
        fld = Q[i, args.comp, :, r].astype(np.float32)                        # (221,)
        nrm = curve_normals(pts)                                              # (221,2)
        np.savez(out / f"run_{i}.npz", points=pts, normals=nrm, pmean=fld)
        manifest.append((i, pts.shape[0]))

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "n_points"])
        w.writerows(manifest)

    print(f"DONE runs={len(manifest)} n_points={manifest[0][1]} "
          f"| target range [{fld.min():.3f},{fld.max():.3f}]")


if __name__ == "__main__":
    main()
