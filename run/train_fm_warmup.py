"""FM-warmup: обучение CNF-карты flow matching'ом на OT-парах (surface -> сфера).

ИЗОЛИРОВАННЫЙ скрипт-эксперимент (train.py не трогает; удалить = rm этого файла).
Simulation-free (вариант B): пары (x_i, y_i=sphere_grid[ind_dec_i]) из
run_N_otsph.npz; сэмплим t~U[0,1], x_t=(1-t)x+t*y, лосс ||v_theta(x_t,t)-(y-x)||^2.
ОДУ на обучении не интегрируется; на инференсе карта = тот же rk4 по v_theta.
С --map-type mlp обучаем прямую карту T(x)=MLP(x) по тем же парам с лоссом ||T(x)-y||^2.

Чекпоинт совместим с build_model_from_ckpt/оракулами: {"epoch","model","cfg"}.

Запуск (в контейнере):
    python -m run.train_fm_warmup --dataset-root /work/drivaer_field_ds \
        --otsph-dir /work/drivaer_field_otsph --split-dir /work/drivaer_field_ds \
        --epochs 200 --log-dir /work/logs/drivaer_field/seed42_map_fmot
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from config.config import TrainConfig
from run.nf_common import build_model
from utils.ahmedml_surface import _normalize_coords

log = logging.getLogger("fm_warmup")


def sphere_grid_np(n: int) -> np.ndarray:
    """1-в-1 sphere_grid из compute_ot_local (порядок узлов важен для ind_dec)."""
    lat = (np.arange(n, dtype=np.float32) + 0.5) / n
    lat = (0.5 - lat) * math.pi
    lon = (np.arange(n, dtype=np.float32) + 0.5) / n
    lon = (lon * 2.0 - 1.0) * math.pi
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    g = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON),
                  np.sin(LAT)], axis=-1)
    return g.reshape(-1, 3).astype(np.float32)


def load_pairs(run: int, root: Path, otd: Path, cache: dict):
    if run in cache:
        return cache[run]
    d = np.load(root / f"run_{run}.npz")
    o = np.load(otd / f"run_{run}_otsph.npz")
    x = _normalize_coords(d["points"].astype(np.float32))
    ind = o["ind_dec"].astype(np.int64)
    assert len(ind) == len(x), f"run {run}: OT n_points {len(ind)} != npz {len(x)}"
    y = sphere_grid_np(int(o["n_sqrt"]))[ind]
    pair = (torch.from_numpy(x), torch.from_numpy(y))
    cache[run] = pair
    return pair


def main():
    p = argparse.ArgumentParser(description="FM-warmup карты на OT-парах (сфера)")
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--otsph-dir", required=True)
    p.add_argument("--split-dir", required=True)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--map-type", choices=["ode", "mlp"], default="ode")
    p.add_argument("--cnf-hidden-width", type=int, default=TrainConfig.cnf_hidden_width)
    p.add_argument("--cnf-hidden-layers", type=int, default=TrainConfig.cnf_hidden_layers)
    p.add_argument("--points-per-mesh", type=int, default=4096, help="0 = все точки меша")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--log-dir", required=True)
    p.add_argument("--endpoint-every", type=int, default=10,
                   help="раз в N эпох мерить ошибку конечных координат ||T(x)-y||")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)
    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(log_dir / "train.log")])

    # модель = стандартный SphereProjFlow (FNO не используется, но нужен для ckpt-совместимости)
    cfg = TrainConfig(dataset_root=a.dataset_root, split_dir=a.split_dir, field="pmean",
                      operator="fno", latent_encoder="projector", seed=a.seed,
                      map_type=a.map_type, cnf_hidden_width=a.cnf_hidden_width,
                      cnf_hidden_layers=a.cnf_hidden_layers,
                      log_dir=str(log_dir))
    cfg.fno_modes = tuple(cfg.fno_modes)
    model = build_model(cfg, device)
    opt = torch.optim.Adam(model.cnf.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    sd = Path(a.split_dir)
    ids = lambda f: [int(x) for x in open(sd / f) if x.strip().isdigit()]
    train_runs, val_runs = ids("train_ids.txt"), ids("val_ids.txt")
    otd = Path(a.otsph_dir)
    train_runs = [r for r in train_runs if (otd / f"run_{r}_otsph.npz").exists()]
    val_runs = [r for r in val_runs if (otd / f"run_{r}_otsph.npz").exists()][:20]
    if not train_runs:
        raise ValueError(f"No OT pairs in {otd} for the training split in {sd}")
    stage = "mlp" if cfg.map_type == "mlp" else "fm"
    log.info("%s-пары: train %d / val %d мешей | %d т./меш | %d эпох",
             stage.upper(), len(train_runs), len(val_runs), a.points_per_mesh, a.epochs)

    root, cache = Path(a.dataset_root), {}
    M = a.points_per_mesh
    json.dump(vars(cfg), open(log_dir / "config.json", "w"), default=str)

    for ep in range(1, a.epochs + 1):
        t0 = time.perf_counter()
        order = np.random.permutation(train_runs)
        tot, nb = 0.0, 0
        model.train()
        for r in order:
            x, y = load_pairs(int(r), root, otd, cache)
            if M > 0:
                idx = torch.randint(0, len(x), (M,))
                xb = x[idx].to(device)
                yb = y[idx].to(device)
            else:
                xb = x.to(device)
                yb = y.to(device)
            if cfg.map_type == "mlp":
                prediction, _ = model.cnf(xb)
                target = yb
            else:
                t = torch.rand(xb.shape[0], 1, device=device)
                xt = (1 - t) * xb + t * yb
                prediction = model.cnf.velocity_net(xt, t.squeeze(-1))
                target = yb - xb
            loss = ((prediction - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        msg = f"{stage} ep {ep:4d}/{a.epochs} | loss {tot/max(nb,1):.5f} | {time.perf_counter()-t0:.1f}s"
        if ep % a.endpoint_every == 0 or ep == a.epochs:
            with torch.no_grad():
                errs = []
                for r in val_runs[:8]:
                    x, y = load_pairs(int(r), root, otd, cache)
                    flowed, _ = model.cnf(x.unsqueeze(0).to(device))
                    errs.append(float((flowed[0] - y.to(device)).norm(dim=1).mean()))
                msg += f" | val endpoint ||phi(x)-y|| = {np.mean(errs):.4f}"
            torch.save({"epoch": ep, "model": model.state_dict(), "cfg": vars(cfg)},
                       log_dir / "checkpoint_last.pt")
        log.info(msg)

    torch.save({"epoch": a.epochs, "model": model.state_dict(), "cfg": vars(cfg)},
               log_dir / "checkpoint_last.pt")
    log.info("готово -> %s", log_dir / "checkpoint_last.pt")


if __name__ == "__main__":
    main()
