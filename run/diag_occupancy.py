"""Оракул заполняемости: как точки лучшей карты распределяются по ячейкам грида.

Гистограмма occupancy (nearest-ячейка), доля пустых ячеек, доля точек в коллизиях,
сравнение с Пуассоном той же плотности. Отвечает на вопрос «ячеек же больше — почему
точки так часто делят одну?».
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from run.infer import build_model_from_ckpt, load_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=20)
    a = p.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ck, dev, a.checkpoint)
    model.eval()

    sd = Path(cfg.split_dir)
    runs = [int(x) for x in open(sd / "test_ids.txt") if x.strip().isdigit()][: a.limit]
    print(f"мешей: {len(runs)} | expand={model.expand_factor}", flush=True)

    hist = np.zeros(8)          # ячейки с 0,1,2,...,6,7+ точками
    coll_pts, tot_pts, tot_cells = 0, 0, 0
    with torch.no_grad():
        for r in runs:
            data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
            v = data["vertices"].unsqueeze(0).to(dev)
            flowed, _ = model.cnf(v)
            N = v.shape[1]
            H = W = max(2, int(math.ceil(math.sqrt(model.expand_factor * N))))
            vg, ug, _, _ = model._coords(flowed[0], H, W)
            ii = vg.round().long().clamp(0, H - 1)
            jj = ug.round().long() % W
            flat = (ii * W + jj).cpu().numpy()
            cnt = np.bincount(flat, minlength=H * W)
            occ = np.bincount(np.clip(cnt, 0, 7), minlength=8)
            hist += occ
            per_pt = cnt[flat]
            coll_pts += int((per_pt > 1).sum())
            tot_pts += N
            tot_cells += H * W

    lam = tot_pts / tot_cells
    pois = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(7)]
    pois.append(1 - sum(pois))
    print(f"\nплотность: {tot_pts} точек / {tot_cells} ячеек = {lam:.3f} точек/ячейку")
    print(f"{'точек в ячейке':>14} {'наша карта':>12} {'Пуассон':>10}")
    for k in range(8):
        lab = f"{k}" if k < 7 else "7+"
        print(f"{lab:>14} {hist[k]/tot_cells*100:>11.2f}% {pois[k]*100:>9.2f}%")
    print(f"\nдоля ТОЧЕК в коллизиях (ячейка с >1 точкой): {coll_pts/tot_pts*100:.1f}%")
    pc = 1 - math.exp(-lam)
    print(f"пуассоновский прогноз той же плотности:      {pc*100:.1f}%")


if __name__ == "__main__":
    main()
