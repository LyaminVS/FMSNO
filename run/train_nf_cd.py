"""Train NF for scalar drag Cd on DrivAerNet (single GPU).

ПОЛНОЕ совпадение с обучением на давление (run/train.py): та же модель (build_model из
единого TrainConfig), тот же forward поля и те же геометрические/reg-лоссы через общую
функцию run.nf_common.cnf_geo_forward. Отличие ТОЛЬКО в data-члене: вместо поля давления
берём cd_head-скаляр (вес n·flow_dir на ВХОДЕ + mean, паритет с OTNO) и MSE к Cd.

Единый источник конфига: пресет NF_CD_PRESET (значения DrivAerNet-Cd) — база; argparse
только ОВЕРРАЙДИТ переданные флаги (dataclasses.replace). Резолвнутый конфиг сохраняется
в out_dir/config.json и в чекпоинты. Так параметры не дрейфуют между Cd и полем.

Данные: run/preprocess_drivaer.py -> datasets/drivaer_ds/run_*.npz (points/normals/cd).
Метрики: MSE, MAE, R2 на физическом Cd (метрика статьи DrivAerNet).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.config import TrainConfig
from run.nf_common import build_model, cnf_geo_forward, param_breakdown
from utils.drivaer_cd import DrivAerCdDataset, discover_runs
from utils.stab_log import StabLogger, grad_norm as stab_grad_norm


# ---- Пресет DrivAerNet-Cd: единственный источник дефолтов (бэкбон OTNO-DrivAerNet, reg OFF) ----
NF_CD_PRESET = TrainConfig(
    dataset_root="datasets/drivaer_ds",
    val_frac=0.15, test_frac=0.15, split_dir=None,
    latent_encoder="projector", latent_geometry="sphere",
    out_channels=1, normal_channels=3,
    expand_factor=3.0,
    fno_modes=(32, 32), fno_hidden=120, fno_layers=4,
    lifting_channels=256, projection_channels=256,
    use_channel_mlp=True, channel_mlp_expansion=1.0,
    norm="group_norm", norm_groups=1,
    factorization="tucker", rank=0.4, domain_padding=0.125,
    cd_head=True, flow_dir=(1.0, 0.0, 0.0),          # вес n·x_hat на входе + mean (как OTNO)
    ode_solver="rk4", ode_steps=8, use_adjoint=False,  # rk4/8 фикс. -> постоянное время эпохи
    cnf_grad_points=10000,
    w_data=1.0, w_sphere=1.0, w_sphere_joint=1.0, w_unif=1.0,
    w_kinetic=0.0, w_jac=0.0, reg_n_points=4096, unif_kernel="gaussian",  # reg OFF (как лучший AhmedML direct)
    nan_guard=True,
    epochs=100, warmup_epochs=50, warmup_points=10000,
    cnf_lr_scale=1, lr=1e-3, weight_decay=1e-4, grad_clip=5.0,
    seed=42,
)


def parse_cfg():
    """Разрешение конфига по слоям: NF_CD_PRESET < --config JSON < CLI-флаги.

    ``--config file.json`` (файл со значениями полей TrainConfig, напр. сохранённый
    из прошлого рана config.json) задаёт базу; любой CLI-флаг переопределяет её.
    Возвращает cfg (log_dir/log_every/ckpt_every/verbose/diag/detect_anomaly — поля cfg).
    """
    field_names = {f.name for f in fields(TrainConfig)}
    # 1) прочитать --config заранее -> база = preset + файл (полный конфиг рана из файла)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args()
    P = NF_CD_PRESET
    if known.config:
        with open(known.config) as f:
            file_over = json.load(f)
        bad = set(file_over) - field_names
        if bad:
            raise SystemExit(f"--config {known.config}: неизвестные поля {sorted(bad)}")
        P = replace(P, **file_over)
    # 2) argparse: дефолты = P (preset+файл); переданные флаги переопределяют
    p = argparse.ArgumentParser(description="NF drag-Cd (single GPU) — паритет с обучением на поле.")
    p.add_argument("--config", default=None,
                   help="JSON с полями TrainConfig (напр. config.json прошлого рана); "
                        "приоритет: preset < config < CLI")
    # вывод/логирование — как поле (поля TrainConfig)
    p.add_argument("--log-dir", default=P.log_dir)
    p.add_argument("--log-every", type=int, default=P.log_every)
    p.add_argument("--ckpt-every", type=int, default=P.ckpt_every)
    # данные / сплит
    p.add_argument("--dataset-root", default=P.dataset_root)
    p.add_argument("--split-dir", default=P.split_dir)
    p.add_argument("--val-frac", type=float, default=P.val_frac)
    p.add_argument("--test-frac", type=float, default=P.test_frac)
    p.add_argument("--seed", type=int, default=P.seed)
    # оптимизация
    p.add_argument("--epochs", type=int, default=P.epochs)
    p.add_argument("--warmup-epochs", type=int, default=P.warmup_epochs)
    p.add_argument("--warmup-points", type=int, default=P.warmup_points)
    p.add_argument("--grad-points", dest="cnf_grad_points", type=int, default=P.cnf_grad_points)
    p.add_argument("--lr", type=float, default=P.lr)
    p.add_argument("--cnf-lr-scale", type=float, default=P.cnf_lr_scale)
    p.add_argument("--cnf-freeze-epochs", type=int, default=P.cnf_freeze_epochs,
                   help="joint-эпох с замороженной картой (lr_CNF=0, только FNO) — паритет с train.py")
    p.add_argument("--cnf-ramp-epochs", type=int, default=P.cnf_ramp_epochs,
                   help="joint-эпох плавной разморозки карты (lr_CNF 0 -> cnf_lr_scale)")
    p.add_argument("--weight-decay", type=float, default=P.weight_decay)
    p.add_argument("--grad-clip", type=float, default=P.grad_clip)
    # модель
    p.add_argument("--latent-encoder", default=P.latent_encoder)
    p.add_argument("--operator", choices=["fno", "sfno"], default=P.operator,
                   help="fno | sfno (сфер-гармоники на латент-гриде; паритет с train.py)")
    p.add_argument("--sphere-grid", choices=["equiangular", "legendre-gauss", "lobatto"], default=P.sphere_grid,
                   help="широтная сетка сферы (splat+SHT): equiangular | legendre-gauss | lobatto (полюс-сгущение, аналог Chebyshev OTNO)")
    p.add_argument("--fno-hidden", type=int, default=P.fno_hidden)
    p.add_argument("--fno-modes", type=int, nargs=2, default=list(P.fno_modes))
    p.add_argument("--fno-layers", type=int, default=P.fno_layers)
    p.add_argument("--lifting-channels", type=int, default=P.lifting_channels)
    p.add_argument("--projection-channels", type=int, default=P.projection_channels)
    p.add_argument("--channel-mlp-dropout", type=float, default=P.channel_mlp_dropout)
    p.add_argument("--expand-factor", type=float, default=P.expand_factor)
    # CNF velocity-сеть
    p.add_argument("--cnf-hidden-width", type=int, default=P.cnf_hidden_width)
    p.add_argument("--cnf-hidden-layers", type=int, default=P.cnf_hidden_layers)
    p.add_argument("--cnf-time-embed-dim", type=int, default=P.cnf_time_embed_dim)
    p.add_argument("--norm", default=P.norm)
    p.add_argument("--factorization", default=P.factorization)
    p.add_argument("--rank", type=float, default=P.rank)
    p.add_argument("--domain-padding", type=float, default=P.domain_padding)
    p.add_argument("--flow-dir", type=float, nargs=3, default=list(P.flow_dir),
                   help="направление потока для веса n·flow_dir (DrivAerNet: длина вдоль x)")
    # веса лоссов (как field; data-член = Cd MSE)
    p.add_argument("--w-data", type=float, default=P.w_data)
    p.add_argument("--w-sphere", type=float, default=P.w_sphere)
    p.add_argument("--w-sphere-joint", type=float, default=P.w_sphere_joint)
    p.add_argument("--w-unif", type=float, default=P.w_unif)
    p.add_argument("--w-kinetic", type=float, default=P.w_kinetic)
    p.add_argument("--w-jac", type=float, default=P.w_jac)
    p.add_argument("--reg-n-points", type=int, default=P.reg_n_points)
    p.add_argument("--unif-kernel", default=P.unif_kernel)
    p.add_argument("--unif-t", type=float, default=P.unif_t)
    p.add_argument("--unif-max-samples", type=int, default=P.unif_max_samples)
    # CNF
    p.add_argument("--map-type", choices=["ode", "mlp"], default=P.map_type)
    p.add_argument("--ode-solver", default=P.ode_solver)
    p.add_argument("--ode-steps", type=int, default=P.ode_steps)
    p.add_argument("--cnf-clip-radius", type=float, default=P.cnf_clip_radius)
    # инфра
    p.add_argument("--no-nan-guard", dest="nan_guard", action="store_false")
    p.set_defaults(nan_guard=P.nan_guard)
    p.add_argument("--verbose", action="store_true", default=P.verbose)
    p.add_argument("--diag", action="store_true", default=P.diag)
    p.add_argument("--detect-anomaly", action="store_true", default=P.detect_anomaly)
    p.add_argument("--stab-log", action=argparse.BooleanOptionalAction, default=P.stab_log,
                   help="лог устойчивости CNF в stab_log.jsonl (как в train.py); обучение не меняет")
    p.add_argument("--stab-every", type=int, default=P.stab_every)
    p.add_argument("--cd-cross-normal", action="store_true", default=P.cd_cross_normal)
    args = p.parse_args()

    # база P (preset+файл); переопределяем полями, у которых есть CLI-флаг (unset флаг = дефолт = P).
    overrides = {f.name: getattr(args, f.name) for f in fields(TrainConfig) if hasattr(args, f.name)}
    cfg = replace(P, **overrides)
    cfg.fno_modes = tuple(cfg.fno_modes)
    cfg.flow_dir = tuple(cfg.flow_dir)
    for a in ("norm", "factorization"):
        v = getattr(cfg, a)
        if isinstance(v, str) and v.lower() == "none":
            setattr(cfg, a, None)
    return cfg


def split_runs(runs, cfg):
    if cfg.split_dir:
        def ids(cands):
            for fn in cands:
                fp = os.path.join(cfg.split_dir, fn)
                if os.path.exists(fp):
                    return [int(t) for t in re.split(r"[^0-9]+", open(fp).read()) if t]
            return []
        rset = set(runs)
        tr = [r for r in ids(["train.txt", "train_ids.txt", "train_design_ids.txt"]) if r in rset]
        va = [r for r in ids(["val.txt", "val_ids.txt", "val_design_ids.txt"]) if r in rset]
        te = [r for r in ids(["test.txt", "test_ids.txt", "test_design_ids.txt"]) if r in rset]
        if tr and va:
            return tr, va, te
    perm = np.random.default_rng(cfg.seed).permutation(runs)
    n = len(perm)
    nv, nt = int(cfg.val_frac * n), int(cfg.test_frac * n)
    return [int(r) for r in perm[nv + nt:]], [int(r) for r in perm[:nv]], [int(r) for r in perm[nv:nv + nt]]


@torch.no_grad()
def evaluate(ds, model, cd_mean, cd_std, unif_kernel, dev, unif_t=2.0, unif_max_samples=2048):
    """Cd (скаляр) — из cd_head модели (вес n·x_hat на ВХОДЕ + mean, как OTNO); + geo-статы."""
    model.eval()
    preds, trues, sph, uni = [], [], 0.0, 0.0
    for s in ds:
        v = s["vertices"].unsqueeze(0).to(dev); n = s["normals"].unsqueeze(0).to(dev)
        pred, geo, _ = cnf_geo_forward(model, v, n, unif_kernel,
                                       unif_t=unif_t, unif_max_samples=unif_max_samples)
        preds.append(float(pred[0].reshape(())) * cd_std + cd_mean); trues.append(float(s["cd"]))
        sph += float(geo["sphere"]); uni += float(geo["unif"])
    model.train()
    p, y = np.array(preds), np.array(trues)
    mse = float(np.mean((p - y) ** 2)); mae = float(np.mean(np.abs(p - y)))
    r2 = float(1 - np.sum((p - y) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))
    return mse, mae, float(np.max(np.abs(p - y))), r2, sph / len(ds), uni / len(ds)


@torch.no_grad()
def warmup_geo_val(ds, model, unif_kernel, warmup_points, dev, unif_t=2.0, unif_max_samples=2048):
    model.eval(); s = u = 0.0
    for rec in ds:
        v = rec["vertices"].unsqueeze(0).to(dev)
        _, geo, _ = cnf_geo_forward(model, v, None, unif_kernel, warmup=True, warmup_points=warmup_points,
                                    unif_t=unif_t, unif_max_samples=unif_max_samples)
        s += float(geo["sphere"]); u += float(geo["unif"])
    model.train()
    return s / len(ds), u / len(ds)


def main():
    cfg = parse_cfg()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    # out-dir как поле: cfg.log_dir или timestamped logs/<...>
    out_dir = str(Path(cfg.log_dir) if cfg.log_dir else Path("logs") / time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    # резолвнутый конфиг -> единый источник, сохраняем рядом с логами
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(cfg), f, indent=2, ensure_ascii=False)

    runs = discover_runs(cfg.dataset_root)
    if not runs:
        raise SystemExit(f"no run_*.npz in {cfg.dataset_root}")
    tr, va, te = split_runs(runs, cfg)
    print(f"{len(runs)} runs -> train {len(tr)} / val {len(va)} / test {len(te)}", flush=True)
    train_ds = DrivAerCdDataset(runs=tr, dataset_root=cfg.dataset_root)
    val_ds = DrivAerCdDataset(runs=va, dataset_root=cfg.dataset_root)
    test_ds = DrivAerCdDataset(runs=te, dataset_root=cfg.dataset_root) if te else None

    allcd = np.array([float(train_ds[i]["cd"]) for i in range(len(train_ds))], np.float32)
    cd_mean, cd_std = float(allcd.mean()), float(max(allcd.std(), 1e-6))

    model = build_model(cfg, dev)
    uk, ut, ums = cfg.unif_kernel, cfg.unif_t, cfg.unif_max_samples
    n_params = sum(pp.numel() for pp in model.parameters())
    bd = param_breakdown(model)   # разбивка параметров: CNF vs FNO (overhead NF = CNF)
    map_desc = f"ODE {cfg.ode_solver}/{cfg.ode_steps}" if cfg.map_type == "ode" else "MLP"
    print(f"params: {n_params/1e6:.2f}M (map {bd['nf']/1e6:.2f}M + FNO {bd['fno']/1e6:.2f}M) | "
          f"NF cd_head=mean(field) | map={map_desc} reg={model.regularize}", flush=True)

    # ---- учёт пиковой GPU-памяти за весь ран (как в статье OTNO) ----
    def peak_gb():
        return torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    writer = SummaryWriter(os.path.join(out_dir, "tb"))
    t_train_start = time.perf_counter()   # полное wall-clock обучения (warmup+joint)

    # ---- оптимайзер: один общий AdamW (обе группы, two-timescale) — как поле.
    # В warmup обе на cfg.lr; при входе в joint lr CNF режется ×scale (momentum сохраняется). ----
    cnf_ids = {id(pp) for pp in model.cnf.parameters()}
    fno_params = [pp for pp in model.parameters() if id(pp) not in cnf_ids]
    cnf_params = [pp for pp in model.parameters() if id(pp) in cnf_ids]
    optimizer = torch.optim.AdamW(
        [{"params": fno_params, "lr": cfg.lr}, {"params": cnf_params, "lr": cfg.lr}],
        weight_decay=cfg.weight_decay)

    # ---- stab-лог (паритет с train.py): наблюдательный, веса и шаги не меняет ----
    stab = None
    if cfg.stab_log:
        _gen = torch.Generator().manual_seed(0)
        _pv = train_ds[0]["vertices"]
        _pi = torch.randperm(_pv.shape[0], generator=_gen)[:4096]
        stab = StabLogger(Path(out_dir), model.cnf, _pv[_pi].unsqueeze(0).float().to(dev),
                          cfg.stab_every, cfg.grad_clip)
        print(f"stab-log: {out_dir}/stab_log.jsonl, проба {int(_pi.numel())} точек, "
              f"каждые {cfg.stab_every} шагов", flush=True)

    # ---- warmup: только CNF на sphere+unif(+рег); тот же optimizer (grad лишь у CNF) ----
    if cfg.warmup_epochs > 0:
        for ep in range(1, cfg.warmup_epochs + 1):
            model.train(); s_sum = u_sum = k_sum = j_sum = 0.0; t = time.perf_counter()
            for s in train_ds:
                v = s["vertices"].unsqueeze(0).to(dev)
                _, geo, _ = cnf_geo_forward(model, v, None, uk, warmup=True, warmup_points=cfg.warmup_points,
                                            unif_t=ut, unif_max_samples=ums)
                loss = (cfg.w_sphere * geo["sphere"] + cfg.w_unif * geo["unif"]
                        + cfg.w_kinetic * geo["kinetic"] + cfg.w_jac * geo["jac"])
                optimizer.zero_grad(); loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if not (cfg.nan_guard and not torch.isfinite(gnorm)):   # nan_guard и в warmup — как поле
                    optimizer.step()
                s_sum += float(geo["sphere"]); u_sum += float(geo["unif"])
                k_sum += float(geo["kinetic"]); j_sum += float(geo["jac"])
            n_tr = len(train_ds)
            vs, vu = warmup_geo_val(val_ds, model, uk, cfg.warmup_points, dev, unif_t=ut, unif_max_samples=ums)
            for k, val in [("sphere", s_sum/n_tr), ("unif", u_sum/n_tr),
                           ("kinetic", k_sum/n_tr), ("jac", j_sum/n_tr),
                           ("val_sphere", vs), ("val_unif", vu)]:
                writer.add_scalar(f"warmup/{k}", val, ep)
            print(f"warmup {ep:3d}/{cfg.warmup_epochs} | sphere {s_sum/n_tr:.4e} unif {u_sum/n_tr:.4e} "
                  f"(kin {k_sum/n_tr:.2e} jac {j_sum/n_tr:.2e}) | val sphere {vs:.4e} unif {vu:.4e} "
                  f"| {time.perf_counter()-t:.1f}s", flush=True)

    # ---- вход в joint: режем lr CNF ×scale + косинус на ТОМ ЖЕ optimizer (как поле) ----
    optimizer.param_groups[1]["lr"] = cfg.lr * cfg.cnf_lr_scale
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    best = float("inf"); best_r2 = float("nan"); best_ep = 0; ep = 0
    joint_time_sum = 0.0; joint_epochs = 0
    order = list(range(len(train_ds)))
    for ep in range(1, cfg.epochs + 1):
        # расписание разморозки карты (паритет с train.py): freeze -> ramp -> target
        _F, _R = cfg.cnf_freeze_epochs, cfg.cnf_ramp_epochs
        _mult = 0.0 if ep <= _F else (1.0 if ep > _F + _R else (ep - _F) / max(_R, 1))
        optimizer.param_groups[1]["lr"] = optimizer.param_groups[0]["lr"] * cfg.cnf_lr_scale * _mult
        model.train(); np.random.shuffle(order); t = time.perf_counter(); stop = False
        tp, ty, s_sum, u_sum, k_sum, j_sum, d_sum = [], [], 0.0, 0.0, 0.0, 0.0, 0.0
        for si, k in enumerate(order, 1):
            s = train_ds[k]
            v = s["vertices"].unsqueeze(0).to(dev); n = s["normals"].unsqueeze(0).to(dev)
            cd = torch.tensor((float(s["cd"]) - cd_mean) / cd_std, device=dev)
            pred, geo, aux = cnf_geo_forward(model, v, n, uk, unif_t=ut, unif_max_samples=ums)
            l_data = (pred[0].reshape(()) - cd) ** 2                  # data-член: cd_head-скаляр vs Cd
            total = (cfg.w_data * l_data + cfg.w_sphere_joint * geo["sphere"]
                     + cfg.w_unif * geo["unif"] + cfg.w_kinetic * geo["kinetic"]
                     + cfg.w_jac * geo["jac"])
            optimizer.zero_grad(); tb = time.perf_counter()
            if cfg.detect_anomaly:
                with torch.autograd.set_detect_anomaly(True):
                    total.backward()
            else:
                total.backward()
            if cfg.diag and not torch.isfinite(total):
                print(f"[DIAG] non-finite loss @ ep{ep} step{si} run{s['run']}", flush=True); stop = True; break
            gn_cnf = stab_grad_norm(model.cnf.parameters()) if stab is not None else 0.0
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            _skip = bool(cfg.nan_guard and not torch.isfinite(gnorm))
            if _skip:
                pass                                                 # пропускаем step на не-finite граде
            else:
                optimizer.step()
            if stab is not None:
                stab.step(ep, si, int(s.get("run", -1)), False,
                          {"sphere": geo["sphere"], "unif": geo["unif"], "total": total},
                          gn_cnf, float(gnorm), _skip, aux["flowed_points"], s)
            with torch.no_grad():
                tp.append(float(pred[0].reshape(())) * cd_std + cd_mean); ty.append(float(s["cd"]))
                s_sum += float(geo["sphere"]); u_sum += float(geo["unif"])
                k_sum += float(geo["kinetic"]); j_sum += float(geo["jac"]); d_sum += float(l_data)
            if cfg.verbose:
                tm = aux.get("timings", {})
                stages = " ".join(f"{kk}={vv:.2f}s" for kk, vv in tm.items() if kk in ("cnf", "splat", "fno", "gather"))
                print(f"  [train {si}/{len(order)}] N={aux['flowed_points'].shape[1]} | {stages} "
                      f"| bwd={time.perf_counter()-tb:.2f}s | data={float(l_data):.3e}", flush=True)
        if stop:
            break
        sched.step(); n_tr = len(train_ds); dt = time.perf_counter() - t
        if stab is not None:
            _ss = stab.end_epoch(ep, False)
            print(f"[stab e{ep}] gn_mean {_ss['gn_mean']:.3e} gn_max {_ss['gn_max']:.3e} clip {_ss['clip_frac']:.2f} "
                  f"skipped {_ss['skipped']} | vmax {_ss['vmax']:.3e} jfro_p99 {_ss['jfro_p99']:.3e} "
                  f"dt*J_p99 {_ss['dt_jfro_p99']:.3f} dt*J_max {_ss['dt_jfro_max']:.3f} | "
                  f"probe_nonfinite {_ss['probe_nonfinite']:.3f} param_absmax {_ss['param_absmax']:.3e}", flush=True)
        joint_time_sum += dt; joint_epochs += 1
        tpa, tya = np.array(tp), np.array(ty)
        tr_mse = float(np.mean((tpa - tya) ** 2)); tr_mae = float(np.mean(np.abs(tpa - tya)))
        tr_r2 = float(1 - np.sum((tpa - tya) ** 2) / max(np.sum((tya - tya.mean()) ** 2), 1e-12))
        for k, val in [("mse", tr_mse), ("mae", tr_mae), ("r2", tr_r2), ("data", d_sum/n_tr),
                       ("sphere", s_sum/n_tr), ("unif", u_sum/n_tr),
                       ("kinetic", k_sum/n_tr), ("jac", j_sum/n_tr), ("epoch_s", dt)]:
            writer.add_scalar(f"train/{k}", val, ep)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], ep)
        writer.add_scalar("train/lr_cnf", optimizer.param_groups[1]["lr"], ep)
        writer.add_scalar("train/gpu_mem_gb", peak_gb(), ep)   # пик аллокации за ран (монотонно)

        if ep % cfg.log_every == 0 or ep == cfg.epochs:
            v_mse, v_mae, v_max, v_r2, v_sph, v_uni = evaluate(val_ds, model, cd_mean, cd_std, uk, dev, ut, ums)
            for k, val in [("mse", v_mse), ("mae", v_mae), ("r2", v_r2), ("sphere", v_sph), ("unif", v_uni)]:
                writer.add_scalar(f"val/{k}", val, ep)
            print(f"epoch {ep:3d}/{cfg.epochs} | train MSE {tr_mse:.3e} R2 {tr_r2:.4f} "
                  f"(sphere {s_sum/n_tr:.2e}) | val MSE {v_mse:.3e} MAE {v_mae:.5f} R2 {v_r2:.4f} "
                  f"(sphere {v_sph:.2e}) | {dt:.1f}s", flush=True)
            if v_mse < best:
                best, best_r2, best_ep = v_mse, v_r2, ep
                torch.save({"model": model.state_dict(), "cd_mean": cd_mean, "cd_std": cd_std,
                            "cfg": vars(cfg), "epoch": ep, "val_mse": v_mse, "val_r2": v_r2},
                           os.path.join(out_dir, "nf_cd_best.pt"))

        if ep % cfg.ckpt_every == 0:   # периодические чекпоинты — как поле
            torch.save({"model": model.state_dict(), "cd_mean": cd_mean, "cd_std": cd_std,
                        "cfg": vars(cfg), "epoch": ep}, os.path.join(out_dir, f"nf_cd_{ep}.pt"))

    torch.save({"model": model.state_dict(), "cd_mean": cd_mean, "cd_std": cd_std,
                "cfg": vars(cfg), "epoch": cfg.epochs}, os.path.join(out_dir, "nf_cd_last.pt"))
    t_metrics = None
    if test_ds is not None:
        best_ck = os.path.join(out_dir, "nf_cd_best.pt")   # тест на ЛУЧШЕМ-val чекпоинте, не на ep-last
        if os.path.exists(best_ck):
            _sd = torch.load(best_ck, map_location=dev, weights_only=False)["model"]
            _meta = _sd.pop("_metadata", None)   # кросс-версия torch кладёт _metadata ключом -> вернуть атрибутом
            if _meta is not None:
                try: _sd._metadata = _meta
                except Exception: pass
            model.load_state_dict(_sd)
        t_mse, t_mae, t_max, t_r2, _, _ = evaluate(test_ds, model, cd_mean, cd_std, uk, dev, ut, ums)
        t_metrics = {"test_mse": t_mse, "test_mae": t_mae, "test_maxae": t_max, "test_r2": t_r2}
        print(f"\nTEST | MSE {t_mse:.3e} MAE {t_mae:.5f} maxMAE {t_max:.5f} R2 {t_r2:.4f}", flush=True)

    # ---- сводка рана: производные величины (не сам конфиг) -> summary.json + TB HParams ----
    peak = peak_gb()
    total_train_s = time.perf_counter() - t_train_start
    mean_epoch_s = joint_time_sum / max(joint_epochs, 1)
    throughput = len(train_ds) / mean_epoch_s if mean_epoch_s > 0 else 0.0  # машин/сек в эпохе
    summary = {"n_params": int(n_params), "n_params_cnf": bd["nf"], "n_params_fno": bd["fno"],
               "peak_gpu_mem_gb": round(peak, 3),
               "total_train_s": round(total_train_s, 1), "mean_epoch_s": round(mean_epoch_s, 2),
               "throughput_samples_s": round(throughput, 3),
               "best_val_mse": best, "best_val_r2": best_r2, "best_epoch": best_ep,
               "epochs_run": min(ep, cfg.epochs), "n_train": len(train_ds),
               "n_val": len(val_ds), "n_test": len(test_ds) if test_ds else 0,
               "cd_mean": cd_mean, "cd_std": cd_std}
    if t_metrics:
        summary.update(t_metrics)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    # плоские hparams (скаляры/строки) -> вкладка HParams TB как дашборд свипа
    hp = {k: (str(v) if isinstance(v, (tuple, list)) else v)
          for k, v in vars(cfg).items() if isinstance(v, (int, float, str, bool, tuple, list)) or v is None}
    hp = {k: ("none" if v is None else v) for k, v in hp.items()}
    writer.add_hparams(hp, {"hparam/best_val_mse": best, "hparam/best_val_r2": best_r2,
                            "hparam/peak_gpu_mem_gb": peak, "hparam/n_params_M": n_params / 1e6,
                            "hparam/total_train_s": total_train_s,
                            "hparam/throughput_samples_s": throughput})
    writer.close()
    print(f"done -> {out_dir} | best val MSE {best:.3e} (ep {best_ep}) | "
          f"peak GPU mem {peak:.2f} GB | {n_params/1e6:.2f}M params | "
          f"train {total_train_s/60:.1f} min ({mean_epoch_s:.1f}s/ep, {throughput:.2f} cars/s)", flush=True)


if __name__ == "__main__":
    main()
