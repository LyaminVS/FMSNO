"""ShapeNet-Car -> OT-данные для OTNO (.pt), воспроизводит OTNO `shapenet/otno/ot_datamodule.py`.

Дословная логика OTNO: тор-грид (R=1, r=0.5) как source, watertight `mesh_{NNN}.ply`
(open3d, 3586 вершин) + `compute_vertex_normals`, давление `press_{NNN}.npy` (3682)
-> срез `concat(press[0:16], press[112:])` = 3586, затем OT (Sinkhorn, geomloss)
source<->target, из плана берём indices_encoder/decoder и transport на тор-грид.

Сохраняет .pt: points, transports, pressures, indices_encoder, indices_decoder, normals
(тот же формат, что читает OTNO `ot_train.py`).

Зависимости:  pip install pot geomloss pykeops open3d numpy torch
  (pykeops на Windows требует MSVC Build Tools; если не встанет --- см. --backend pot,
   он считает Sinkhorn плотно через POT без keops, для ShapeNet это дёшево.)

Запуск (Windows, GPU):
    python run\preprocess_shapenet_ot.py --expand 3.0 --device cuda
"""
import argparse
from pathlib import Path
from timeit import default_timer

import numpy as np
import torch
import open3d as o3d


def torus_grid(n_s_sqrt, R=1.0, r=0.5):
    theta = torch.linspace(0, 2 * torch.pi, n_s_sqrt + 1)[:-1]
    phi = torch.linspace(0, 2 * torch.pi, n_s_sqrt + 1)[:-1]
    X, Y = torch.meshgrid(theta, phi, indexing="ij")
    pts = torch.stack((X, Y)).reshape((2, -1)).T
    x = (R + r * torch.cos(pts[:, 0])) * torch.cos(pts[:, 1])
    y = (R + r * torch.cos(pts[:, 0])) * torch.sin(pts[:, 1])
    z = r * torch.sin(pts[:, 0])
    return torch.stack((x, y, z), axis=1)


def read_indices(fp):
    return [l.strip() for l in open(fp) if l.strip().isdigit()]


def ot_plan(source, target, reg, backend, device):
    """Возвращает плотный OT-план gamma (n_source, n_target)."""
    if backend == "geomloss":
        from ot.bregman import empirical_sinkhorn2_geomloss
        _, log = empirical_sinkhorn2_geomloss(X_s=source, X_t=target, reg=reg, log=True)
        return log["lazy_plan"][:].detach()
    # backend == "pot": плотный Sinkhorn через POT (без keops). При reg=1e-6 нужен
    # log-домен (иначе exp(-M/reg) занулится) -> method="sinkhorn_log".
    import ot as pot
    M = torch.cdist(source, target) ** 2
    a = torch.full((source.shape[0],), 1.0 / source.shape[0], device=device)
    b = torch.full((target.shape[0],), 1.0 / target.shape[0], device=device)
    return pot.sinkhorn(a, b, M, reg, method="sinkhorn_log", numItermax=2000)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=r"C:\Users\vasilii\Documents\NormalizingFlowsNO\datasets\ShapeNet-Car")
    p.add_argument("--out", default=r"C:\Users\vasilii\Documents\NormalizingFlowsNO\datasets\shapenet_ot")
    p.add_argument("--expand", type=float, default=3.0, help="alpha (латент=expand*N); лучший у OTNO=3")
    p.add_argument("--reg", type=float, default=1e-06)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", choices=["geomloss", "pot"], default="geomloss")
    args = p.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    src = Path(args.src)
    data = src / "data"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ids = read_indices(src / "watertight_meshes.txt")
    N, n_t = len(ids), 3586
    n_s_sqrt = int(np.sqrt(args.expand) * np.ceil(np.sqrt(n_t)))
    source = torus_grid(n_s_sqrt).to(device)
    print(f"{N} машин | n_t={n_t} | латент={n_s_sqrt}^2={n_s_sqrt**2} | device={device} | backend={args.backend}")

    all_points = torch.zeros((N, n_t, 3), dtype=torch.float32)
    all_normals = torch.zeros((N, n_t, 3), dtype=torch.float32)
    all_transports = torch.zeros((N, 3, n_s_sqrt, n_s_sqrt), dtype=torch.float32)
    all_pressures = torch.zeros((N, n_t), dtype=torch.float32)
    all_ie = torch.zeros((N, n_s_sqrt ** 2), dtype=torch.long)
    all_id = torch.zeros((N, n_t), dtype=torch.long)
    non_surj = 0

    for k, idx in enumerate(ids):
        t = default_timer()
        mesh = o3d.io.read_triangle_mesh(str(data / f"mesh_{idx.zfill(3)}.ply"))
        target = torch.from_numpy(np.asarray(mesh.vertices).astype(np.float32)).to(device)
        mesh.compute_vertex_normals()
        normal = torch.from_numpy(np.asarray(mesh.vertex_normals).astype(np.float32))
        pr = np.load(data / f"press_{idx.zfill(3)}.npy")
        pr = np.concatenate((pr[0:16], pr[112:]), axis=0).astype(np.float32)

        gamma = ot_plan(source, target, args.reg, args.backend, device)
        gamma_enc = gamma / torch.norm(gamma, p=1, dim=1, keepdim=True)
        transport = torch.mm(gamma_enc, target)
        distances = torch.cdist(transport, target)
        ie = torch.argmin(distances, dim=1)
        idd = torch.argmin(distances, dim=0)
        transport = target[ie].T.reshape((3, n_s_sqrt, n_s_sqrt))
        if len(torch.unique(ie)) != n_t:
            non_surj += 1

        all_points[k] = target.cpu()
        all_normals[k] = normal
        all_pressures[k] = torch.from_numpy(pr)
        all_ie[k] = ie.cpu()
        all_id[k] = idd.cpu()
        all_transports[k] = transport.cpu()
        del gamma, gamma_enc, distances
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if k % 50 == 0:
            print(f"  {k:3d}/{N}  car {idx}  uniq={len(torch.unique(ie))}/{n_t}  {default_timer()-t:.2f}s")

    dst = out / f"torus_OTmean_expand{args.expand}.pt"
    torch.save({"points": all_points, "transports": all_transports, "pressures": all_pressures,
                "indices_encoder": all_ie, "indices_decoder": all_id, "normals": all_normals}, dst)
    print(f"готово: {dst}  | non_surjective={non_surj}")


if __name__ == "__main__":
    main()
