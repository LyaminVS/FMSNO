"""Инференс + сохранение промежуточных результатов для визуализации (один ран AhmedML).

Грузит чекпойнт SphereProjFlow (CNF -> projector -> FNO), прогоняет ОДИН ран и
сохраняет данные под две визуализации:

  1) «куда переходят точки» меш->сфера: траектория ОДУ (полилинии) + конечные
     облака (нормализованный меш и сфера), с прорежением (--viz-subsample).
  2) давление на поверхности + срезы: облако точек (сырые физ. координаты) с
     pred/true давлением, и профили давления вдоль режущих плоскостей.

Всегда пишет ``infer_run{R}.npz`` (все массивы) и ``metrics_run{R}.json``.
Если есть ``pyvista`` — пишет ``.vtp`` (для ParaView); если ``matplotlib`` —
PNG срезов. Без них скрипт всё равно работает (npz/csv).

Требует: torch, torchdiffeq, **neuralop того же коммита, что при обучении**
(иначе чекпойнт не распакуется — спектральные веса FNO это кастомные тензоры).

Запуск (нужен только один npz, напр. run_12.npz в --dataset-root):
    python -m run.infer --checkpoint logs/<ts>/checkpoint_best.pt --run 12 --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config import TrainConfig, DEFAULT_DS_ROOT
from run.nf_common import build_model
from utils.ahmedml_surface import AhmedMLSurfaceDataset, build_run_index


def resolve_target_norm(ckpt: dict, ckpt_path=None):
    """Как стандартизовать таргет для ЭТОГО чекпоинта (так же, как при его обучении).

    None -> per-sample. Сюда попадают и легаси-чекпоинты: до 2026-09-30 ключа ``target_norm`` в
            сохранённом cfg не было, модели учились на per-sample стандартизации.
    dict -> {"mean", "std"}: глобальные константы по train из ``target_norm.json`` в папке рана
            (ищем рядом с чекпоинтом, затем в сохранённом ``log_dir``).
    """
    raw = ckpt.get("cfg") or {}
    if raw.get("target_norm", "per_sample") != "global":
        return None
    cands = []
    if ckpt_path is not None:
        cands.append(Path(ckpt_path).resolve().parent / "target_norm.json")
    if raw.get("log_dir"):
        cands.append(Path(raw["log_dir"]) / "target_norm.json")
    for f in cands:
        if f.exists():
            tn = json.loads(f.read_text())
            return {"mean": float(tn["mean"]), "std": float(tn["std"])}
    raise FileNotFoundError(
        "чекпоинт обучен с target_norm=global, но target_norm.json не найден ("
        + ", ".join(str(c) for c in cands) + "); положите его рядом с чекпоинтом")


def build_model_from_ckpt(ckpt: dict, device: torch.device, ckpt_path=None):
    """Собрать SphereProjFlow из сохранённого cfg (зеркало train.py) и загрузить веса.

    В возвращаемый cfg кладётся ``cfg.tnorm`` (см. resolve_target_norm) — его надо передать в load_run.
    """
    field_names = {f.name for f in fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in ckpt["cfg"].items() if k in field_names})
    cfg.fno_modes = tuple(cfg.fno_modes)
    # дефолт TrainConfig теперь global; чекпоинт БЕЗ ключа — это старый per-sample ран
    cfg.target_norm = (ckpt.get("cfg") or {}).get("target_norm", "per_sample")
    cfg.tnorm = resolve_target_norm(ckpt, ckpt_path)

    sd = ckpt["model"]
    if "_metadata" in sd:                # кросс-версия torch иногда кладёт _metadata ключом
        meta = sd.pop("_metadata")
        try:
            sd._metadata = meta          # вернуть как атрибут OrderedDict (туда его ждёт load)
        except Exception:
            pass
    # lifting/projection: берём РЕАЛЬНЫЕ размеры из весов чекпоинта (надёжнее, чем cfg-дефолты,
    # которые для старых ckpt подставляют новый дефолт 256 вместо ratio-значения 128)
    _lc = getattr(cfg, "lifting_channels", None) or int(getattr(cfg, "lifting_channel_ratio", 2) * cfg.fno_hidden)
    _pc = getattr(cfg, "projection_channels", None) or int(getattr(cfg, "projection_channel_ratio", 2) * cfg.fno_hidden)
    if "fno.lifting.fcs.0.weight" in sd:
        _lc = int(sd["fno.lifting.fcs.0.weight"].shape[0])
    if "fno.projection.fcs.0.weight" in sd:
        _pc = int(sd["fno.projection.fcs.0.weight"].shape[0])
    cfg.lifting_channels, cfg.projection_channels = _lc, _pc
    model = build_model(cfg, device)
    model.regularize = model.profile = model.diag = False
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # допускается лишь отсутствие буфера flow_dir (появился позже; для инференса не нужен)
    assert not unexpected, f"unexpected keys in ckpt: {unexpected}"
    assert set(missing) <= {"flow_dir"}, f"missing keys beyond flow_dir: {missing}"
    model.eval()
    return model, cfg


def load_run(run: int, dataset_root, seed: int, tnorm):
    """Вернуть нормализованный вход модели + СЫРЫЕ физ. координаты/давление для viz.

    tnorm — из ``cfg.tnorm`` (build_model_from_ckpt): None = per-sample, {"mean","std"} = глобальная
    по train. Параметр обязательный намеренно: без него таргет молча стандартизуется не так, как
    при обучении чекпоинта.
    """
    kw = (dict(target_norm="global", target_mean=tnorm["mean"], target_std=tnorm["std"]) if tnorm
          else dict(target_norm="per_sample"))
    ds = AhmedMLSurfaceDataset(runs=[run], dataset_root=dataset_root, seed=seed,
                               cache_mode="subsampled", **kw)
    b = ds[0]
    npz_path = build_run_index(dataset_root)[run]
    d = np.load(npz_path)
    return {
        "vertices": b["vertices"],          # (N,3) нормализованные — вход модели
        "normals": b["normals"],            # (N,3)
        "t_mean": float(b["target_mean"]),
        "t_std": float(b["target_std"]),
        "raw_points": np.asarray(d["points"], dtype=np.float32),  # (N,3) физ. координаты
        "true_p": np.asarray(d["pmean"], dtype=np.float32).reshape(-1),  # физ. давление
    }


@torch.no_grad()
def infer(model, vertices, normals, device):
    """Forward + траектория ОДУ. Возвращает (pred_std (N,), sphere (N,3), traj (T,N,3))."""
    v = vertices.unsqueeze(0).to(device)      # (1,N,3)
    n = normals.unsqueeze(0).to(device)
    pred, aux = model(v, n)                    # pred (1,N,1)
    flowed, _log_det, traj = model.cnf(v, return_intermediates=True)  # траектория шагов ОДУ
    sphere = flowed / flowed.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    traj = torch.stack(traj, dim=0)[:, 0]      # (T, N, 3) в нормализованном пространстве
    return pred[0, :, 0].cpu().numpy(), sphere[0].cpu().numpy(), traj.cpu().numpy()


def compute_metrics(pred_p, true_p, t_mean, t_std):
    """relL2/rmse (физ.) + relmse (станд., как при обучении)."""
    err = pred_p - true_p
    relL2 = float(np.linalg.norm(err) / max(np.linalg.norm(true_p), 1e-8))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ps, ts = (pred_p - t_mean) / t_std, (true_p - t_mean) / t_std
    relmse = float(np.mean((ps - ts) ** 2) / max(np.mean(ts ** 2), 1e-8))
    return {"relL2": relL2, "rmse": rmse, "relmse": relmse}


# ---- запись viz-артефактов (pyvista / matplotlib опциональны) ----

def _try_pyvista():
    try:
        import pyvista as pv  # noqa
        return pv
    except Exception:
        return None


def save_point_cloud_vtp(pv, path, points, arrays: dict):
    poly = pv.PolyData(np.ascontiguousarray(points, dtype=np.float32))
    for k, val in arrays.items():
        poly[k] = np.asarray(val)
    poly.save(str(path))


def save_trajectory_vtp(pv, path, traj_sub):
    """traj_sub: (T, M, 3) -> полилинии (по одной на точку), скаляры t и pid."""
    T, M, _ = traj_sub.shape
    pts = np.ascontiguousarray(traj_sub.transpose(1, 0, 2).reshape(M * T, 3), dtype=np.float32)
    cells = np.empty(M * (T + 1), dtype=np.int64)
    for m in range(M):
        base = m * (T + 1)
        cells[base] = T
        cells[base + 1: base + 1 + T] = np.arange(m * T, (m + 1) * T)
    poly = pv.PolyData(pts)
    poly.lines = cells
    poly["t"] = np.tile(np.linspace(0.0, 1.0, T), M)
    poly["pid"] = np.repeat(np.arange(M), T)
    poly.save(str(path))


def save_slices(out_dir, run, raw_points, pred_p, true_p, axis: int, n_slices: int):
    """Профили давления вдоль n_slices плоскостей, перпендикулярных `axis`. CSV (+PNG)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
    coord = raw_points[:, axis]
    extent = float(coord.max() - coord.min())
    half = 0.01 * extent + 1e-9                       # тонкий слой ~1% протяжённости оси
    positions = np.quantile(coord, np.linspace(0.1, 0.9, n_slices))
    others = [a for a in range(3) if a != axis]
    axis_name = "xyz"[axis]
    for k, pos in enumerate(positions):
        mask = np.abs(coord - pos) < half
        if mask.sum() < 5:
            continue
        sel, pp, pt = raw_points[mask], pred_p[mask], true_p[mask]
        xa = others[int(np.argmax([np.ptp(sel[:, a]) for a in others]))]   # ведущая ось в плоскости
        order = np.argsort(sel[:, xa])
        x = sel[order, xa]
        rows = np.column_stack([x, pp[order], pt[order]])
        csv = out_dir / f"slice_run{run}_{axis_name}{k}.csv"
        np.savetxt(csv, rows, delimiter=",", header=f"{'xyz'[xa]},pred,true", comments="")
        if plt is not None:
            plt.figure(figsize=(7, 4))
            plt.plot(x, rows[:, 2], ".-", ms=3, lw=0.8, label="true")
            plt.plot(x, rows[:, 1], ".-", ms=3, lw=0.8, label="pred")
            plt.xlabel("xyz"[xa]); plt.ylabel("pressure")
            plt.title(f"run {run} | slice {axis_name}={pos:.3f} (n={mask.sum()})")
            plt.legend(); plt.tight_layout()
            plt.savefig(out_dir / f"slice_run{run}_{axis_name}{k}.png", dpi=120)
            plt.close()


def parse_args():
    p = argparse.ArgumentParser(description="Inference + viz dumps for SphereProjFlow on one AhmedML run.")
    p.add_argument("--checkpoint", required=True, help="путь к checkpoint_best.pt / checkpoint_100.pt")
    p.add_argument("--run", type=int, required=True, help="id рана (валидационный, напр. 12)")
    p.add_argument("--dataset-root", default=str(DEFAULT_DS_ROOT), help="папка с run_{R}.npz (нужен только этот ран)")
    p.add_argument("--out-dir", default=None, help="куда писать (по умолч. <ckpt_dir>/infer)")
    p.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    p.add_argument("--viz-subsample", type=int, default=4000, help="точек для viz потока (0 = все)")
    p.add_argument("--slice-axis", choices=["x", "y", "z"], default="y", help="ось, перпендикулярная срезам")
    p.add_argument("--slice-count", type=int, default=5, help="сколько срезов")
    p.add_argument("--seed", type=int, default=0, help="сид прорежения viz")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model_from_ckpt(ckpt, device, args.checkpoint)

    data = load_run(args.run, args.dataset_root, cfg.seed, cfg.tnorm)
    pred_std, sphere, traj = infer(model, data["vertices"], data["normals"], device)

    t_mean, t_std = data["t_mean"], data["t_std"]
    pred_p = pred_std * t_std + t_mean                 # физ. давление (предсказание)
    true_p = data["true_p"]
    raw_points = data["raw_points"]
    mesh_norm = traj[0]                                # нормализованный меш (вход CNF)
    metrics = compute_metrics(pred_p, true_p, t_mean, t_std)
    print(f"run {args.run} | N={len(true_p)} | relL2={metrics['relL2']:.4f} "
          f"rmse={metrics['rmse']:.4f} relmse={metrics['relmse']:.4f}")
    # покрытие сферического латента: какую долю сферы накрывают направления карты
    lat = np.degrees(np.arcsin(np.clip(sphere[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(sphere[:, 1], sphere[:, 0]))
    H, W = 64, 128
    yi = ((90 - lat) / 180 * (H - 1)).astype(int).clip(0, H - 1)
    xi = ((lon + 180) / 360 * (W - 1)).astype(int).clip(0, W - 1)
    occ = len({(int(a), int(b)) for a, b in zip(yi, xi)}) / (H * W)
    print(f"  sphere coverage: {occ*100:.0f}%  lat[{lat.min():.0f},{lat.max():.0f}] "
          f"lon[{lon.min():.0f},{lon.max():.0f}]")

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).resolve().parent / "infer"
    out_dir.mkdir(parents=True, exist_ok=True)

    # прорежение для viz потока (траектории/облака)
    N = raw_points.shape[0]
    m = N if (not args.viz_subsample or args.viz_subsample >= N) else args.viz_subsample
    idx = np.random.default_rng(args.seed).choice(N, size=m, replace=False)

    # --- всегда: npz со всеми промежуточными массивами ---
    np.savez_compressed(
        out_dir / f"infer_run{args.run}.npz",
        raw_points=raw_points, mesh_norm=mesh_norm, sphere=sphere,
        traj=traj[:, idx], traj_idx=idx,            # траектория (прорежённая)
        pred_p=pred_p, true_p=true_p, error=pred_p - true_p,
        t_mean=t_mean, t_std=t_std, **metrics,
    )
    with open(out_dir / f"metrics_run{args.run}.json", "w") as f:
        json.dump({"run": args.run, "n_points": int(N), **metrics}, f, indent=2)

    # --- срезы давления (CSV + PNG) ---
    save_slices(out_dir, args.run, raw_points, pred_p, true_p,
                axis="xyz".index(args.slice_axis), n_slices=args.slice_count)

    # --- VTP (ParaView), если есть pyvista ---
    pv = _try_pyvista()
    if pv is not None:
        # 1) давление на поверхности (сырые координаты)
        save_point_cloud_vtp(pv, out_dir / f"surface_run{args.run}.vtp", raw_points,
                             {"pred": pred_p, "true": true_p, "error": pred_p - true_p})
        # 2) куда переходят точки: меш и сфера (прорежённые), общий hue по исходным координатам
        hue = raw_points[idx]
        save_point_cloud_vtp(pv, out_dir / f"mesh_sub_run{args.run}.vtp", mesh_norm[idx],
                             {"orig_x": hue[:, 0], "orig_y": hue[:, 1], "orig_z": hue[:, 2],
                              "pred": pred_p[idx]})
        save_point_cloud_vtp(pv, out_dir / f"sphere_sub_run{args.run}.vtp", sphere[idx],
                             {"orig_x": hue[:, 0], "orig_y": hue[:, 1], "orig_z": hue[:, 2],
                              "pred": pred_p[idx]})
        # 3) траектории потока полилиниями
        save_trajectory_vtp(pv, out_dir / f"flow_paths_run{args.run}.vtp", traj[:, idx])
        print(f"saved VTP + npz + slices in {out_dir}")
    else:
        print(f"pyvista нет -> только npz + json + CSV срезов в {out_dir} "
              f"(для .vtp: pip install pyvista)")


if __name__ == "__main__":
    main()
