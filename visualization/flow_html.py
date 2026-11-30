"""Интерактивный HTML потока CNF: ползунок по шагам ОДУ (0=меш … N=сфера).

Читает ``infer_run{R}.npz`` (массив траектории ``traj`` (T, M, 3) + цвета) и пишет
самодостаточный ``flow_run{R}.html``: 3D-облако точек, которое ползунком/кнопкой
Play морфится от кузова к сфере. Цвет по давлению (или исходной координате) —
постоянный на точку, так видно, куда уезжает каждая область.

Зависимости: numpy + plotly (без torch/neuralop). Открывается в любом браузере.

Запуск (из корня репо):
    python -m visualization.flow_html --run 12
    python -m visualization.flow_html --run 12 --color x          # по передней/задней части
    python -m visualization.flow_html --run 12 --max-points 8000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def find_infer_dir() -> Path:
    cands = sorted(Path("logs").glob("*/infer"))
    if not cands:
        raise SystemExit("Не нашёл logs/*/infer — укажи --infer-dir явно.")
    return cands[-1]


def main():
    p = argparse.ArgumentParser(description="Интерактивный HTML потока CNF (ползунок по шагам ОДУ).")
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--infer-dir", default=None, help="по умолч. последняя logs/*/infer")
    p.add_argument("--color", choices=["pred", "x", "y", "z"], default="pred",
                   help="чем красить точки (постоянно на точку)")
    p.add_argument("--max-points", type=int, default=6000, help="ограничить число точек для браузера")
    p.add_argument("--point-size", type=float, default=2.0)
    p.add_argument("--cdn", action="store_true", help="не вшивать plotly.js (меньше файл, нужен интернет)")
    args = p.parse_args()

    d = Path(args.infer_dir) if args.infer_dir else find_infer_dir()
    npz = np.load(d / f"infer_run{args.run}.npz")
    traj = npz["traj"]               # (T, M, 3): шаги ОДУ для прорежённых точек
    idx = npz["traj_idx"]            # индексы этих точек в полном облаке
    T, M, _ = traj.shape

    # цвет (постоянный на точку): давление или исходная координата
    if args.color == "pred":
        color = npz["pred_p"][idx]
        ctitle = "pred"
    else:
        color = npz["raw_points"][idx][:, "xyz".index(args.color)]
        ctitle = f"orig_{args.color}"

    # доп. прорежение, если точек слишком много для плавного браузера
    if args.max_points and M > args.max_points:
        sel = np.random.default_rng(0).choice(M, size=args.max_points, replace=False)
        traj, color = traj[:, sel], color[sel]
        M = args.max_points

    cmin, cmax = np.percentile(color, [2, 98])

    def scatter(t):
        return go.Scatter3d(
            x=traj[t, :, 0], y=traj[t, :, 1], z=traj[t, :, 2], mode="markers",
            marker=dict(size=args.point_size, color=color, colorscale="Turbo",
                        cmin=cmin, cmax=cmax, colorbar=dict(title=ctitle)),
            hoverinfo="skip", showlegend=False)

    frames = [go.Frame(data=[scatter(t)], name=str(t)) for t in range(T)]
    fig = go.Figure(data=[scatter(0)], frames=frames)

    steps = [dict(method="animate", label=str(t),
                  args=[[str(t)], dict(mode="immediate",
                                       frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))]) for t in range(T)]
    r = 1.05
    fig.update_layout(
        title=f"CNF поток меш→сфера (run {args.run}) — ползунок = шаг ОДУ (0=меш, {T-1}=сфера)",
        sliders=[dict(active=0, currentvalue=dict(prefix="ODE step: "), steps=steps)],
        scene=dict(xaxis=dict(range=[-r, r]), yaxis=dict(range=[-r, r]),
                   zaxis=dict(range=[-r, r]), aspectmode="cube"),
        updatemenus=[dict(type="buttons", showactive=False, x=0.05, y=0.05, xanchor="left",
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=350, redraw=True),
                                                         fromcurrent=True)]),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(mode="immediate",
                                                           frame=dict(duration=0, redraw=False))])])],
        margin=dict(l=0, r=0, t=40, b=0),
    )

    out = d / f"flow_run{args.run}.html"
    fig.write_html(str(out), include_plotlyjs=("cdn" if args.cdn else True))
    print(f"saved {out}  ({M} точек × {T} шагов)")


if __name__ == "__main__":
    main()
