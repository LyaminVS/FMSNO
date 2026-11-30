"""Оракул C: концентрация splat-пола по точкам + связь с кривизной геометрии.

1) Лоренц: доля суммарной квадратичной ошибки round-trip в топ-1/5/10/20/50% точек.
2) "Если топ-X% точек были бы идеальны" -> остаточный пол (потенциал адаптивной карты).
3) Кривизна (инференс-доступная: средн. 1-cos нормалей 8 kNN-соседей): лифт ошибки в
   топ-декиле кривизны + пересечение топ-10% ошибки с топ-10% кривизны.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from run.infer import build_model_from_ckpt, load_run


def knn_curvature(pts, nrm, k=8, chunk=2048):
    """Средняя (1 - cos) нормалей до k соседей — прокси кривизны."""
    N = pts.shape[0]
    out = torch.empty(N, device=pts.device)
    for s in range(0, N, chunk):
        d = torch.cdist(pts[s:s + chunk], pts)              # (c, N)
        idx = d.topk(k + 1, largest=False).indices[:, 1:]   # (c, k) без себя
        nb = nrm[idx]                                       # (c, k, 3)
        cos = (nb * nrm[s:s + chunk, None, :]).sum(-1).abs()  # |cos| (знак нормалей произволен)
        out[s:s + chunk] = (1 - cos).mean(1)
    return out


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
    print(f"мешей: {len(runs)}", flush=True)

    tops = [0.01, 0.05, 0.10, 0.20, 0.50]
    shares = {t: [] for t in tops}          # доля ошибки в топ-t точек
    resid = {t: [] for t in tops}           # пол, если топ-t точек идеальны
    lift10, overlap10, floors = [], [], []
    with torch.no_grad():
        for r in runs:
            data = load_run(r, cfg.dataset_root, cfg.seed, cfg.tnorm)
            v = data["vertices"].unsqueeze(0).to(dev)
            nrm = data["normals"].to(dev)
            tm, ts = float(data["t_mean"]), float(data["t_std"])
            true_p = np.asarray(data["true_p"]).reshape(-1)
            tp = torch.tensor((true_p - tm) / ts, dtype=torch.float32, device=dev).reshape(-1, 1)

            flowed, _ = model.cnf(v)
            N = v.shape[1]
            H = W = max(2, int(math.ceil(math.sqrt(model.expand_factor * N))))
            vg, ug, wr, wc = model._coords(flowed[0], H, W)
            Pg = model._splat(tp, vg, ug, H, W, wr, wc)
            back = model._gather(Pg, vg, ug, H, W, wr, wc)[:, 0]

            err_p = (back.cpu().numpy() * ts + tm) - true_p
            e2 = torch.tensor(err_p ** 2, device=dev)
            tot = float(e2.sum())
            floors.append(float(np.linalg.norm(err_p) / max(np.linalg.norm(true_p), 1e-8)))

            order = torch.argsort(e2, descending=True)
            cum = torch.cumsum(e2[order], 0)
            for t in tops:
                k = max(1, int(t * N))
                sh = float(cum[k - 1] / tot)
                shares[t].append(sh)
                resid[t].append(math.sqrt(max(1 - sh, 0.0)) * floors[-1])

            curv = knn_curvature(v[0], nrm)
            k10 = max(1, int(0.10 * N))
            top_err = set(order[:k10].cpu().numpy().tolist())
            top_crv = set(torch.argsort(curv, descending=True)[:k10].cpu().numpy().tolist())
            overlap10.append(len(top_err & top_crv) / k10)
            crv_idx = torch.argsort(curv, descending=True)[:k10]
            lift10.append(float(e2[crv_idx].mean() / e2.mean()))

    fl = np.mean(floors) * 100
    print(f"\n=== пол (bilinear round-trip) = {fl:.2f}% ===")
    print(f"{'топ-X% точек':>13} {'доля ошибки':>12} {'пол если их занулить':>21}")
    for t in tops:
        print(f"{t*100:>12.0f}% {np.mean(shares[t])*100:>11.1f}% {np.mean(resid[t])*100:>20.2f}%")
    print(f"\nкривизна (инференс-доступная):")
    print(f"  лифт ошибки в топ-10% кривизны  = x{np.mean(lift10):.2f} (1.0 = нет связи)")
    print(f"  пересечение топ-10%err и топ-10%curv = {np.mean(overlap10)*100:.1f}% (10% = случайно)")


if __name__ == "__main__":
    main()
