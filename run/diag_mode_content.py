"""Диагностика: сколько информации поля теряется на (а) splat'е и (б) усечении до M мод.

Настоящее давление -> splat на грид (через CNF-карту чекпоинта) -> [опц. FFT, оставить
M мод, обратно] -> gather в точки -> метрики бенчмарка. Модель НЕ предсказывает — это
оракул: лучшее, что архитектура могла бы дать.
  Floor A = splat round-trip (потолок из-за splat'а).
  Floor B = splat + усечение до M мод (splat + моды).
  (B - A) = вклад усечения мод. Если B≈A -> моды не при чём (splat уже всё срезал).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from run.infer import build_model_from_ckpt, load_run


def mets(pred_p, true_p, ts):
    err = pred_p - true_p
    rl2 = float(np.linalg.norm(err) / max(np.linalg.norm(true_p), 1e-8))
    rl1 = float(np.abs(err).sum() / max(np.abs(true_p).sum(), 1e-8))
    es = err / ts
    return [rl2 * 100, rl1 * 100, float(np.mean(es ** 2)) * 100,
            float(np.mean(np.abs(es))) * 10, float(np.max(np.abs(es)))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--modes", type=int, default=32)
    a = p.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ck, dev, a.checkpoint)
    model.eval()
    M = a.modes

    sd = Path(cfg.split_dir)
    test = [int(x) for x in open(sd / "test_ids.txt") if x.strip().isdigit()][: a.limit]
    print(f"мешей: {len(test)} | modes={M} | expand={model.expand_factor}", flush=True)

    A, B = [], []
    with torch.no_grad():
        for k, r in enumerate(test, 1):
            data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
            v = data["vertices"].unsqueeze(0).to(dev)
            tm, ts = float(data["t_mean"]), float(data["t_std"])
            true_p = np.asarray(data["true_p"]).reshape(-1)
            tp_std = torch.tensor((true_p - tm) / ts, dtype=torch.float32, device=dev).reshape(-1, 1)

            flowed, _ = model.cnf(v)                       # (1, N, 3)
            N = v.shape[1]
            if model.expand_factor:
                H = W = max(2, int(math.ceil(math.sqrt(model.expand_factor * N))))
            else:
                H, W = model.equirect_height, model.equirect_width
            vg, ug, wr, wc = model._coords(flowed[0], H, W)
            Pg = model._splat(tp_std, vg, ug, H, W, wr, wc)        # (1, H, W)

            predA = model._gather(Pg, vg, ug, H, W, wr, wc)[:, 0].cpu().numpy() * ts + tm
            A.append(mets(predA, true_p, ts))

            F = torch.fft.rfft2(Pg)                                # (1, H, W//2+1)
            mask = torch.zeros_like(F)
            kh = min(M, H // 2)
            kw = min(M, F.shape[-1])
            mask[..., :kh, :kw] = 1.0
            mask[..., H - kh:, :kw] = 1.0                          # низкие моды обоих знаков по H
            Pgt = torch.fft.irfft2(F * mask, s=(H, W))
            predB = model._gather(Pgt, vg, ug, H, W, wr, wc)[:, 0].cpu().numpy() * ts + tm
            B.append(mets(predB, true_p, ts))
            if k % 10 == 0 or k == len(test):
                print(f"  {k}/{len(test)}", flush=True)

    A, B = np.array(A), np.array(B)
    lbl = ["RelL2 %", "RelL1 %", "MSE x1e-2", "MAE x1e-1", "MaxAE"]
    print("\n=== Floor A: splat round-trip (без усечения мод) ===")
    for i, l in enumerate(lbl):
        print(f"  {l:10} = {A[:, i].mean():.2f}")
    print(f"\n=== Floor B: splat + {M} мод (FFT-усечение) ===")
    for i, l in enumerate(lbl):
        print(f"  {l:10} = {B[:, i].mean():.2f}")
    print(f"\n=== Вклад усечения мод (B - A) ===")
    for i, l in enumerate(lbl):
        print(f"  {l:10} = {B[:, i].mean() - A[:, i].mean():+.2f}")


if __name__ == "__main__":
    main()
