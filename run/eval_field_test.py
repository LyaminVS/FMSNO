"""Test-эвал field-чекпоинта на официальном test_ids.txt.

Метрики в формате DrivAerNet++ лендерборда: MSE, MAE, MaxAE (на стандартизованном
давлении) + RelL2/RelL1 (инвариантны). Пер-машина, затем среднее.

--down-npoints CSV (design,n_down): для full-res eval грид берётся ПЕР-МЕШ как в
прорежённой версии — HxH, H=ceil(sqrt(expand_factor*N_down)) — а gather во ВСЕ
full-res точки. Без него грид динамический sqrt(exp*N_full) (для прорежённого eval ок).

Запуск (в контейнере):
    python -m run.eval_field_test --checkpoint <ckpt> --device cuda \
      [--dataset-root <dir> --split-dir <dir> --down-npoints <csv>]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import numpy as np
import torch

from run.infer import build_model_from_ckpt, load_run


def main():
    p = argparse.ArgumentParser(description="test-эвал поля на официальном test_ids")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="только первые N (0=все)")
    p.add_argument("--dataset-root", default=None, help="переопределить root данных (full-res)")
    p.add_argument("--split-dir", default=None, help="переопределить dir с test_ids.txt")
    p.add_argument("--down-npoints", default=None,
                   help="CSV design,n_down -> грид пер-меш как в прорежённой (sqrt(exp*N_down))")
    p.add_argument("--eval-expand", type=float, default=None,
                   help="override expand_factor alpha at inference")
    p.add_argument("--subsample-frac", type=float, default=None,
                   help="subsample to fraction of full mesh points (per-mesh)")
    p.add_argument("--subsample", type=int, default=0,
                   help="подвыборка входного меша до N точек (тренировочная плотность -> малый грид, для проверки)")
    a = p.parse_args()

    device = torch.device(a.device)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ckpt, device, a.checkpoint)
    if a.eval_expand:
        model.expand_factor = a.eval_expand
        print("eval-expand override: alpha="+str(a.eval_expand), flush=True)
    if a.dataset_root:
        cfg.dataset_root = a.dataset_root
    if a.split_dir:
        cfg.split_dir = a.split_dir

    # пер-меш грид как в прорежённой версии: run -> design -> N_down -> H
    grid_of_run = {}
    if a.down_npoints:
        down = {r["design"].strip(): int(r["n_down"]) for r in csv.DictReader(open(a.down_npoints))}
        man = {int(r["run"]): r["design"].strip()
               for r in csv.DictReader(open(os.path.join(cfg.dataset_root, "manifest.csv")))}
        exp = cfg.expand_factor or 3.0
        for run, des in man.items():
            if des in down:
                grid_of_run[run] = max(2, int(math.ceil(math.sqrt(exp * down[des]))))
        gs = list(grid_of_run.values())
        print(f"пер-меш грид (как прорежённый): {len(gs)} мешей, H в [{min(gs)},{max(gs)}] "
              f"mean {int(np.mean(gs))}", flush=True)

    sd = Path(cfg.split_dir)
    test_runs = [int(x) for x in open(sd / "test_ids.txt") if x.strip().isdigit()]
    if a.limit:
        test_runs = test_runs[: a.limit]
    print(f"TEST: {len(test_runs)} машин | split_dir={cfg.split_dir} root={cfg.dataset_root}", flush=True)

    RL2, RL1, MSE, MAE, MAXAE, RMSE = [], [], [], [], [], []
    for i, r in enumerate(test_runs, 1):
        data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
        _Nf = data["vertices"].shape[0]
        _sub = int(a.subsample_frac * _Nf) if a.subsample_frac else a.subsample
        if _sub and _sub < _Nf:   # тренировочная плотность
            idx = torch.randperm(_Nf)[: _sub]
            data = {**data, "vertices": data["vertices"][idx], "normals": data["normals"][idx],
                    "true_p": np.asarray(data["true_p"]).reshape(-1)[idx.numpy()]}
        if r in grid_of_run:                       # зафиксировать грид этого меша
            g = grid_of_run[r]
            model.expand_factor = 0
            model.equirect_height = model.equirect_width = g
        with torch.no_grad():
            v = data["vertices"].unsqueeze(0).to(device)
            n = data["normals"].unsqueeze(0).to(device)
            out = model(v, n)                      # lean: без траектории/сферы
            pred = out[0] if isinstance(out, tuple) else out
            pred_std = pred[0, :, 0].detach().cpu().numpy()
            del v, n, out, pred
            if device.type == "cuda":
                torch.cuda.empty_cache()
        tm, ts = float(data["t_mean"]), float(data["t_std"])
        pred_p = np.asarray(pred_std).reshape(-1) * ts + tm
        true_p = np.asarray(data["true_p"]).reshape(-1)
        err = pred_p - true_p
        RL2.append(np.linalg.norm(err) / max(np.linalg.norm(true_p), 1e-8))
        RL1.append(np.abs(err).sum() / max(np.abs(true_p).sum(), 1e-8))
        RMSE.append(np.sqrt(np.mean(err ** 2)))
        es = err / ts
        MSE.append(np.mean(es ** 2)); MAE.append(np.mean(np.abs(es))); MAXAE.append(np.max(np.abs(es)))
        if i % 50 == 0 or i == len(test_runs):
            print(f"  {i:4d}/{len(test_runs)} | mean RelL2={np.mean(RL2)*100:.2f}%", flush=True)

    f = lambda x: float(np.mean(x))
    print("\n===== TEST (формат лендерборда DrivAerNet++) =====")
    print(f"  n машин   = {len(RL2)}")
    print(f"  RelL2     = {f(RL2)*100:.2f} %")
    print(f"  RelL1     = {f(RL1)*100:.2f} %")
    print(f"  MSE       = {f(MSE):.4f}   -> ×10^-2: {f(MSE)*100:.2f}")
    print(f"  MAE       = {f(MAE):.4f}   -> ×10^-1: {f(MAE)*10:.2f}")
    print(f"  MaxAE     = {f(MAXAE):.4f}")
    print(f"  RMSE(физ) = {f(RMSE):.3f}")


if __name__ == "__main__":
    main()
