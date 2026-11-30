"""Оракул #3: пол nearest-присвоения (OTNO-стиль чтения) на нашей карте/гриде.

Каждая точка пишет ИСТИННОЕ давление в ближайшую ячейку (коллизии -> среднее),
читает из неё же. Ошибка только от коллизий (точки, делящие ячейку).
Floor ~0-3% => выходной nearest-gather снимает splat-пол 13%.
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

    floors, coll_rates = [], []
    with torch.no_grad():
        for r in runs:
            data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
            v = data["vertices"].unsqueeze(0).to(dev)
            tm, ts = float(data["t_mean"]), float(data["t_std"])
            true_p = np.asarray(data["true_p"]).reshape(-1)
            tp = torch.tensor((true_p - tm) / ts, dtype=torch.float32, device=dev)

            flowed, _ = model.cnf(v)
            N = v.shape[1]
            H = W = max(2, int(math.ceil(math.sqrt(model.expand_factor * N))))
            vg, ug, _, _ = model._coords(flowed[0], H, W)
            ii = vg.round().long().clamp(0, H - 1)
            jj = ug.round().long() % W
            flat = ii * W + jj

            ssum = torch.zeros(H * W, device=dev).index_add_(0, flat, tp)
            cnt = torch.zeros(H * W, device=dev).index_add_(0, flat, torch.ones_like(tp))
            cell_mean = ssum / cnt.clamp_min(1.0)
            back = cell_mean[flat]                                   # nearest read-back

            pred_p = back.cpu().numpy() * ts + tm
            fl = float(np.linalg.norm(pred_p - true_p) / max(np.linalg.norm(true_p), 1e-8))
            coll = float((cnt[flat] > 1).float().mean())             # доля точек в ячейках с >1 точкой
            floors.append(fl); coll_rates.append(coll)

    print(f"\n=== nearest (биективный) пол ===")
    print(f"  relL2 floor = {np.mean(floors)*100:.2f}%  (min {np.min(floors)*100:.2f} max {np.max(floors)*100:.2f})")
    print(f"  доля точек с коллизиями = {np.mean(coll_rates)*100:.1f}%")
    print(f"  (билинейный пол был 13.5%)")


if __name__ == "__main__":
    main()
