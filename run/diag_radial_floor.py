"""Пол «карты без unif» = радиальная проекция d=x/|x| (то, к чему сходится
warmup без uniformity: sphere-лосс в нуле, тангенциально ничего не движется).

Считает bilinear и nearest round-trip пол + концентрацию (топ-10%) для проекции,
сравнение с обученной unif-картой (bilinear 13.15% / nearest 10.73%).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from run.infer import build_model_from_ckpt, load_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="любой чекпоинт (нужны cfg+splat-методы)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=20)
    a = p.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ck, dev, a.checkpoint)
    model.eval()

    sd = Path(cfg.split_dir)
    runs = [int(x) for x in open(sd / "test_ids.txt") if x.strip().isdigit()][: a.limit]
    print(f"мешей: {len(runs)} | карта = радиальная проекция x/|x| (без CNF)", flush=True)

    fb, fn, top10 = [], [], []
    with torch.no_grad():
        for r in runs:
            data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
            v = data["vertices"].to(dev)                       # (N,3) нормированные
            tm, ts = float(data["t_mean"]), float(data["t_std"])
            true_p = np.asarray(data["true_p"]).reshape(-1)
            tp = torch.tensor((true_p - tm) / ts, dtype=torch.float32, device=dev).reshape(-1, 1)

            flowed = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)   # радиальная проекция
            N = v.shape[0]
            H = W = max(2, int(math.ceil(math.sqrt(model.expand_factor * N))))
            vg, ug, wr, wc = model._coords(flowed, H, W)

            Pg = model._splat(tp, vg, ug, H, W, wr, wc)
            back = model._gather(Pg, vg, ug, H, W, wr, wc)[:, 0]
            err = back.cpu().numpy() * ts + tm - true_p
            fb.append(float(np.linalg.norm(err) / max(np.linalg.norm(true_p), 1e-8)))
            e2 = np.sort(err ** 2)[::-1]
            top10.append(float(e2[: max(1, N // 10)].sum() / max(e2.sum(), 1e-12)))

            ii = vg.round().long().clamp(0, H - 1)
            jj = ug.round().long() % W
            flat = ii * W + jj
            ssum = torch.zeros(H * W, device=dev).index_add_(0, flat, tp[:, 0])
            cnt = torch.zeros(H * W, device=dev).index_add_(0, flat, torch.ones(N, device=dev))
            backn = (ssum / cnt.clamp_min(1.0))[flat]
            errn = backn.cpu().numpy() * ts + tm - true_p
            fn.append(float(np.linalg.norm(errn) / max(np.linalg.norm(true_p), 1e-8)))

    print(f"\n=== радиальная проекция (без unif) ===")
    print(f"  bilinear пол = {np.mean(fb)*100:.2f}%   (unif-карта: 13.15%)")
    print(f"  nearest  пол = {np.mean(fn)*100:.2f}%   (unif-карта: 10.73%)")
    print(f"  доля ошибки в топ-10% точек = {np.mean(top10)*100:.1f}%  (unif-карта: 91.6%)")


if __name__ == "__main__":
    main()
