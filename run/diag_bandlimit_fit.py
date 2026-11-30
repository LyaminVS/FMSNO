"""Оракул #4b: потолок «FNO(K мод) + честный (точный) gather».

Лучшая band-limited функция K x K Фурье-мод на карте (v,u), вычисляемая ТОЧНО в
позициях точек: ridge-решение нормальных уравнений по 80% точек, метрика на 20%
held-out точек (и на train — как чистая ёмкость). Никакого грида/интерполяции.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from run.infer import build_model_from_ckpt, load_run


def fit_eval(vg, ug, H, W, y, K, dev, lam=1e-4, chunk=2048):
    """Фит Re(A c) ~ y, A = exp(i 2pi (kv v/H + ku u/W)), kv,ku in [-K/2, K/2)."""
    ks = torch.arange(-(K // 2), K // 2, device=dev, dtype=torch.float32)
    KV, KU = torch.meshgrid(ks, ks, indexing="ij")
    KV = KV.reshape(-1); KU = KU.reshape(-1)                    # (M,)
    M = KV.shape[0]
    n = vg.shape[0]
    idx = torch.randperm(n, device=dev)
    ntr = int(0.8 * n)
    tr, te = idx[:ntr], idx[ntr:]

    def phases(sel):
        ph = 2 * math.pi * (vg[sel, None] * KV[None, :] / H + ug[sel, None] * KU[None, :] / W)
        return torch.complex(torch.cos(ph), torch.sin(ph))      # (n_sel, M)

    AtA = torch.zeros(M, M, dtype=torch.complex64, device=dev)
    Aty = torch.zeros(M, dtype=torch.complex64, device=dev)
    for s in range(0, ntr, chunk):
        sel = tr[s:s + chunk]
        A = phases(sel)
        AtA += A.conj().T @ A
        Aty += A.conj().T @ y[sel].to(torch.complex64)
    AtA += lam * ntr * torch.eye(M, dtype=torch.complex64, device=dev)
    c = torch.linalg.solve(AtA, Aty)

    def rl2(sel):
        preds = []
        for s in range(0, sel.shape[0], chunk):
            preds.append((phases(sel[s:s + chunk]) @ c).real)
        pred = torch.cat(preds)
        t = y[sel]
        return float(torch.linalg.norm(pred - t) / torch.linalg.norm(t).clamp_min(1e-8))
    return rl2(tr), rl2(te)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--ks", type=int, nargs="+", default=[32, 48, 64, 96])
    a = p.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ck, dev, a.checkpoint)
    model.eval()

    sd = Path(cfg.split_dir)
    runs = [int(x) for x in open(sd / "test_ids.txt") if x.strip().isdigit()][: a.limit]
    print(f"мешей: {len(runs)} | K={a.ks}", flush=True)

    res = {K: ([], []) for K in a.ks}
    with torch.no_grad():
        for r in runs:
            data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
            v = data["vertices"].unsqueeze(0).to(dev)
            tm, ts = float(data["t_mean"]), float(data["t_std"])
            true_p = np.asarray(data["true_p"]).reshape(-1)
            # relL2 на физическом давлении == на стандартизованном со сдвигом; используем физ.
            y = torch.tensor(true_p, dtype=torch.float32, device=dev)
            flowed, _ = model.cnf(v)
            N = v.shape[1]
            H = W = max(2, int(math.ceil(math.sqrt(model.expand_factor * N))))
            vg, ug, _, _ = model._coords(flowed[0], H, W)
            for K in a.ks:
                rtr, rte = fit_eval(vg, ug, H, W, y, K, dev)
                res[K][0].append(rtr); res[K][1].append(rte)
            print(f"  run {r}: " + " | ".join(
                f"K={K}: tr {np.mean(res[K][0][-1])*100:.1f}/te {np.mean(res[K][1][-1])*100:.1f}%"
                for K in a.ks), flush=True)

    print(f"\n=== потолок K-модовой функции с ТОЧНОЙ читкой (mean {len(runs)} мешей) ===")
    print(f"{'K':>4} {'DOF':>7} {'train relL2':>12} {'heldout relL2':>14}")
    for K in a.ks:
        print(f"{K:>4} {K*K:>7} {np.mean(res[K][0])*100:>11.2f}% {np.mean(res[K][1])*100:>13.2f}%")
    print("(bilinear-пол 13.5% | nearest 10.7% | NF-модель ~13.9%)")


if __name__ == "__main__":
    main()
