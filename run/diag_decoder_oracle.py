"""Оракул decoder-head: снимается ли splat/gather-пол per-point декодером.

Сплатим ИСТИННОЕ давление на грид (как diag_mode_content, Floor A = билинейный gather
~13%). Затем вместо билинейного gather учим маленький MLP: вход = 3x3-окрестность
ячеек грида + coverage-маска + дробное положение точки в ячейке + нормаль ->
давление точки. Обучение на train-мешах, метрика на held-out мешах.

Если held-out relL2 << 13% -> пол снимается декодером, ставим decoder-head в модель.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from run.infer import build_model_from_ckpt, load_run


def mesh_features(model, data, dev):
    """Фичи per-point: 3x3 значений грида + 3x3 coverage + dv,du + нормаль (3). И база."""
    v = data["vertices"].unsqueeze(0).to(dev)
    tm, ts = float(data["t_mean"]), float(data["t_std"])
    true_p = np.asarray(data["true_p"]).reshape(-1)
    tp_std = torch.tensor((true_p - tm) / ts, dtype=torch.float32, device=dev).reshape(-1, 1)

    with torch.no_grad():
        flowed, _ = model.cnf(v)
        N = v.shape[1]
        H = W = max(2, int(math.ceil(math.sqrt(model.expand_factor * N))))
        vg, ug, wr, wc = model._coords(flowed[0], H, W)
        Pg = model._splat(tp_std, vg, ug, H, W, wr, wc)                    # (1,H,W)
        cov = model._splat(torch.ones_like(tp_std), vg, ug, H, W, wr, wc)  # 1=покрыта, 0=пусто
        base = model._gather(Pg, vg, ug, H, W, wr, wc)[:, 0]               # билинейный baseline

        i0 = torch.floor(vg).long()
        j0 = torch.floor(ug).long()
        dv = (vg - i0.to(vg.dtype)).unsqueeze(1)
        du = (ug - j0.to(ug.dtype)).unsqueeze(1)
        neigh, cmask = [], []
        for di in (-1, 0, 1):
            ii = (i0 + di).clamp(0, H - 1)
            for dj in (-1, 0, 1):
                jj = (j0 + dj) % W
                neigh.append(Pg[0, ii, jj].unsqueeze(1))
                cmask.append(cov[0, ii, jj].unsqueeze(1))
        nrm = data["normals"].to(dev)
        X = torch.cat(neigh + cmask + [dv, du, nrm], dim=1)                # (N, 23)
        y = tp_std[:, 0]
    return X.cpu(), y.cpu(), base.cpu().numpy(), true_p, tm, ts


def relL2(pred_std, true_p, tm, ts):
    pred_p = pred_std * ts + tm
    return float(np.linalg.norm(pred_p - true_p) / max(np.linalg.norm(true_p), 1e-8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-train", type=int, default=12)
    p.add_argument("--n-eval", type=int, default=6)
    p.add_argument("--steps", type=int, default=4000)
    a = p.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ck, dev, a.checkpoint)
    model.eval()

    sd = Path(cfg.split_dir)
    runs = [int(x) for x in open(sd / "test_ids.txt") if x.strip().isdigit()][: a.n_train + a.n_eval]
    tr_runs, ev_runs = runs[: a.n_train], runs[a.n_train:]
    print(f"train-мешей {len(tr_runs)} | eval-мешей {len(ev_runs)}", flush=True)

    Xs, ys = [], []
    ev = []
    for r in tr_runs:
        X, y, _, _, _, _ = mesh_features(model, load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm), dev)
        Xs.append(X); ys.append(y)
    for r in ev_runs:
        ev.append(mesh_features(model, load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm), dev))
    Xtr = torch.cat(Xs).to(dev); ytr = torch.cat(ys).to(dev)
    print(f"train-точек: {len(Xtr)} | dim {Xtr.shape[1]}", flush=True)

    mlp = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.GELU(),
                        nn.Linear(256, 256), nn.GELU(),
                        nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1)).to(dev)
    opt = torch.optim.Adam(mlp.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    for s in range(a.steps):
        idx = torch.randint(0, len(Xtr), (8192,), device=dev)
        loss = ((mlp(Xtr[idx])[:, 0] - ytr[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (s + 1) % 1000 == 0:
            print(f"  step {s+1}/{a.steps} mse {loss.item():.5f}", flush=True)

    print("\n=== held-out меши: билинейный gather vs decoder-оракул ===")
    b_all, d_all = [], []
    with torch.no_grad():
        for k, (X, y, base, true_p, tm, ts) in enumerate(ev):
            pred = mlp(X.to(dev))[:, 0].cpu().numpy()
            rb = relL2(base, true_p, tm, ts)
            rd = relL2(pred, true_p, tm, ts)
            b_all.append(rb); d_all.append(rd)
            print(f"  меш {ev_runs[k]}: bilinear {rb*100:.2f}% -> decoder {rd*100:.2f}%")
    print(f"\nСРЕДНЕЕ: bilinear-пол {np.mean(b_all)*100:.2f}%  ->  decoder-пол {np.mean(d_all)*100:.2f}%")


if __name__ == "__main__":
    main()
