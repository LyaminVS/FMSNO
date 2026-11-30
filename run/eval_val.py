"""Среднее relL2 по val-набору для чекпойнта — сверка с логом обучения.

Воспроизводит split обучения (discover_runs + numpy default_rng(seed).permutation,
round(val_frac*N)) и считает обычный relL2 (||pred-true||/||true|| на восстановленном
поле — как метрика "relL2" в логе и как у OTNO) по каждой val-машине, затем усредняет
(как evaluate() в train.py). Доп. печатает стандартизованный relL2 (= val/data,
метрика отбора checkpoint_best) для ясности.

Запуск (в контейнере):
    python -m run.eval_val --checkpoint logs/<ts>/checkpoint_last.pt --device cuda
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from run.infer import build_model_from_ckpt, load_run, infer, compute_metrics
from utils.ahmedml_surface import discover_runs


def main():
    p = argparse.ArgumentParser(description="mean физического relL2 по val-набору")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0, help="только первые N val-машин (0 = все)")
    a = p.parse_args()

    device = torch.device(a.device)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ckpt, device, a.checkpoint)

    runs = cfg.runs if cfg.runs is not None else discover_runs(cfg.dataset_root)
    perm = np.random.default_rng(cfg.seed).permutation(runs)
    n_val = max(1, round(cfg.val_frac * len(perm))) if cfg.val_frac > 0 else 0
    val_runs = sorted(int(r) for r in perm[:n_val])
    if a.limit:
        val_runs = val_runs[: a.limit]
    print(f"val: {len(val_runs)} машин | seed={cfg.seed} val_frac={cfg.val_frac} root={cfg.dataset_root}",
          flush=True)

    rels, rels_std, rmses = [], [], []
    for i, r in enumerate(val_runs, 1):
        data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
        pred_std, _sphere, _traj = infer(model, data["vertices"], data["normals"], device)
        pred_p = pred_std * data["t_std"] + data["t_mean"]
        m = compute_metrics(pred_p, data["true_p"], data["t_mean"], data["t_std"])
        # стандартизованный relL2 (= val/data, по нему отбирается checkpoint_best)
        tgt_std = ((data["true_p"] - data["t_mean"]) / data["t_std"]).reshape(-1)
        prd_std = np.asarray(pred_std).reshape(-1)
        rl2_std = float(np.linalg.norm(prd_std - tgt_std) / max(np.linalg.norm(tgt_std), 1e-8))
        rels.append(m["relL2"]); rels_std.append(rl2_std); rmses.append(m["rmse"])
        if i % 10 == 0 or i == len(val_runs):
            print(f"  {i:3d}/{len(val_runs)} | бегущее mean relL2={np.mean(rels):.4f}", flush=True)

    rels = np.asarray(rels)
    print(f"\n=== val mean relL2 (обычный, как в логе / vs OTNO) = {rels.mean():.4f}  "
          f"(std {rels.std():.4f}, min {rels.min():.4f}, max {rels.max():.4f}) по {len(rels)} машинам ===")
    print(f"    relL2 станд. (= val/data, метрика отбора best) = {np.mean(rels_std):.4f}")
    print(f"    rmse = {np.mean(rmses):.4f}")
    order = np.argsort(-rels)
    print("    худшие 5 (run, relL2): " +
          ", ".join(f"{val_runs[i]}:{rels[i]:.4f}" for i in order[:5]))
    print("    лучшие 5 (run, relL2): " +
          ", ".join(f"{val_runs[i]}:{rels[i]:.4f}" for i in order[-5:]))


if __name__ == "__main__":
    main()
