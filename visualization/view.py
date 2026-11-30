"""Просмотр результатов инференса (pyvista) — без ParaView.

Виды:
  surface  — давление на поверхности (облако точек), цвет по pred/true/error;
  flow     — линии потока CNF (меш->сфера), цвет по t (0=меш, 1=сфера);
  corr     — соответствие: меш и сфера рядом, оба раскрашены по исходной координате;
  all      — три панели в одном окне.

Запуск (интерактивное окно), из корня репо:
    python -m visualization.view --run 12 --what surface --scalar pred
    python -m visualization.view --run 12 --what flow
    python -m visualization.view --run 12 --what corr
    python -m visualization.view --run 12 --what all
Скриншоты вместо окна (PNG в <infer-dir>): добавь --save
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pyvista as pv


def find_infer_dir() -> Path:
    cands = sorted(Path("logs").glob("*/infer"))
    if not cands:
        raise SystemExit("Не нашёл logs/*/infer — укажи --infer-dir явно.")
    return cands[-1]


def parse_args():
    p = argparse.ArgumentParser(description="Просмотр инференса (pyvista).")
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--infer-dir", default=None, help="по умолч. последняя logs/*/infer")
    p.add_argument("--what", choices=["surface", "flow", "corr", "all"], default="surface")
    p.add_argument("--scalar", choices=["pred", "true", "error"], default="pred", help="для surface")
    p.add_argument("--cmap", default="turbo")
    p.add_argument("--point-size", type=float, default=4.0)
    p.add_argument("--save", action="store_true", help="сохранить PNG вместо интерактивного окна")
    return p.parse_args()


def add_surface(pl, d, run, scalar, cmap, ps):
    m = pv.read(d / f"surface_run{run}.vtp")
    pl.add_mesh(m, scalars=scalar, cmap=cmap, point_size=ps,
                render_points_as_spheres=True, style="points", scalar_bar_args={"title": scalar})
    pl.add_text(f"surface: {scalar}", font_size=10)


def add_flow(pl, d, run, cmap):
    m = pv.read(d / f"flow_paths_run{run}.vtp")
    pl.add_mesh(m, scalars="t", cmap=cmap, line_width=1, scalar_bar_args={"title": "t (0=mesh,1=sphere)"})
    pl.add_text("flow paths mesh->sphere", font_size=10)


def main():
    a = parse_args()
    d = Path(a.infer_dir) if a.infer_dir else find_infer_dir()
    run = a.run
    kw = dict(off_screen=a.save)

    if a.what == "corr":
        # меш и сфера рядом, оба по orig_x
        pl = pv.Plotter(shape=(1, 2), **kw)
        pl.subplot(0, 0)
        pl.add_mesh(pv.read(d / f"mesh_sub_run{run}.vtp"), scalars="orig_x", cmap=a.cmap,
                    point_size=a.point_size, render_points_as_spheres=True, style="points")
        pl.add_text("mesh (car)", font_size=10)
        pl.subplot(0, 1)
        pl.add_mesh(pv.read(d / f"sphere_sub_run{run}.vtp"), scalars="orig_x", cmap=a.cmap,
                    point_size=a.point_size, render_points_as_spheres=True, style="points")
        pl.add_text("sphere", font_size=10)
        pl.link_views()
    elif a.what == "all":
        pl = pv.Plotter(shape=(1, 3), **kw)
        pl.subplot(0, 0); add_surface(pl, d, run, a.scalar, a.cmap, a.point_size)
        pl.subplot(0, 1); add_flow(pl, d, run, a.cmap)
        pl.subplot(0, 2)
        pl.add_mesh(pv.read(d / f"sphere_sub_run{run}.vtp"), scalars="orig_x", cmap=a.cmap,
                    point_size=a.point_size, render_points_as_spheres=True, style="points")
        pl.add_text("sphere (orig_x)", font_size=10)
    else:
        pl = pv.Plotter(**kw)
        if a.what == "surface":
            add_surface(pl, d, run, a.scalar, a.cmap, a.point_size)
        else:
            add_flow(pl, d, run, a.cmap)

    if a.save:
        out = d / f"view_{a.what}_run{run}.png"
        pl.screenshot(str(out))
        print(f"saved {out}")
    else:
        pl.show()


if __name__ == "__main__":
    main()
