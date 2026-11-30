"""Оракул #4: «честный» спектральный gather — тригонометрический интерполянт грида,
вычисленный в ТОЧНОЙ дробной позиции каждой точки (FFT zero-pad upsample xU ~ спектр).

A) spectral round-trip: splat(истина) -> спектральная читка в точках.
B) capacity: грид-значения ПОДГОНЯЮТСЯ к точечным данным (Ландвебер) при спектральной
   читке -> потолок того, что мог бы выдать FNO с таким gather.
Сравнение с bilinear-полом (13.5%) и nearest (10.7%).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from run.infer import build_model_from_ckpt, load_run


def fft_upsample(g, U):
    """(1,H,W) -> (1,H*U,W*U) тригонометрическая интерполяция через zero-pad спектра."""
    _, H, W = g.shape
    G = torch.fft.fft2(g)
    G = torch.fft.fftshift(G, dim=(-2, -1))
    HP, WP = H * U, W * U
    P = torch.zeros(g.shape[0], HP, WP, dtype=G.dtype, device=g.device)
    r0, c0 = (HP - H) // 2, (WP - W) // 2
    P[:, r0:r0 + H, c0:c0 + W] = G
    P = torch.fft.ifftshift(P, dim=(-2, -1))
    return torch.fft.ifft2(P).real * (U * U)


def spec_gather(g, vg, ug, U):
    """Спектральная читка: upsample xU + билинейно на мелком гриде (ошибка O(1/U^2))."""
    _, H, W = g.shape
    fine = fft_upsample(g, U)                       # (1,HU,WU)
    HU, WU = H * U, W * U
    vf = (vg * U).clamp(0, HU - 1 - 1e-4)
    uf = (ug * U) % WU
    i0 = vf.floor().long(); j0 = uf.floor().long()
    dv = vf - i0.to(vf.dtype); du = uf - j0.to(uf.dtype)
    i1 = (i0 + 1).clamp(0, HU - 1); j1 = (j0 + 1) % WU
    f = fine[0]
    return ((1 - dv) * (1 - du) * f[i0, j0] + (1 - dv) * du * f[i0, j1]
            + dv * (1 - du) * f[i1, j0] + dv * du * f[i1, j1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--upsample", type=int, default=8)
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--eta", type=float, default=0.7)
    a = p.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ck, dev, a.checkpoint)
    model.eval()

    sd = Path(cfg.split_dir)
    runs = [int(x) for x in open(sd / "test_ids.txt") if x.strip().isdigit()][: a.limit]
    print(f"мешей: {len(runs)} | U={a.upsample} iters={a.iters}", flush=True)

    fa, fb, fbase = [], [], []
    with torch.no_grad():
        for r in runs:
            data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
            v = data["vertices"].unsqueeze(0).to(dev)
            tm, ts = float(data["t_mean"]), float(data["t_std"])
            true_p = np.asarray(data["true_p"]).reshape(-1)
            tp = torch.tensor((true_p - tm) / ts, dtype=torch.float32, device=dev).reshape(-1, 1)

            flowed, _ = model.cnf(v)
            N = v.shape[1]
            H = W = max(2, int(math.ceil(math.sqrt(model.expand_factor * N))))
            vg, ug, wr, wc = model._coords(flowed[0], H, W)

            Pg = model._splat(tp, vg, ug, H, W, wr, wc)                 # (1,H,W)
            base = model._gather(Pg, vg, ug, H, W, wr, wc)[:, 0]

            predA = spec_gather(Pg, vg, ug, a.upsample)

            g = Pg.clone()                                              # B: подгонка грида
            for _ in range(a.iters):
                res = (tp[:, 0] - spec_gather(g, vg, ug, a.upsample)).unsqueeze(1)
                g = g + a.eta * model._splat(res, vg, ug, H, W, wr, wc)
            predB = spec_gather(g, vg, ug, a.upsample)

            def rl2(x):
                pp = x.cpu().numpy() * ts + tm
                return float(np.linalg.norm(pp - true_p) / max(np.linalg.norm(true_p), 1e-8))
            fbase.append(rl2(base)); fa.append(rl2(predA)); fb.append(rl2(predB))

    print(f"\n=== полы (mean по {len(runs)} мешам) ===")
    print(f"  bilinear gather (база)          = {np.mean(fbase)*100:.2f}%")
    print(f"  A: spectral gather (splat истины)= {np.mean(fa)*100:.2f}%")
    print(f"  B: spectral gather + fit грида   = {np.mean(fb)*100:.2f}%  <- потолок FNO с честным gather")


if __name__ == "__main__":
    main()
