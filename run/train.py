"""
Обучение пайплайна CNF -> GINO на поверхностных данных AhmedML
(boundary_{run}.vtp) для прямого предсказания давления ``pMean``.

Вход GINO — 9 каналов: физ. координаты (3) || координаты после CNF (3) || нормаль (3).
Обучается вся модель целиком (и NF/CNF, и FNO/GINO).

Все настраиваемые параметры собраны в :class:`config.config.TrainConfig`; каждый
переопределяется одноимённым CLI-флагом. Веса частей лосса — ``w_data`` /
``w_sphere`` / ``w_unif``. Все случайные операции зафиксированы сидом ``seed``.

Логирование: Python ``logging`` (консоль + ``<log_dir>/train.log``), TensorBoard
(``<log_dir>/tb``), чекпойнты (``<log_dir>/checkpoint_*.pt``).

Запуск (из корня репозитория):
    python -m run.train --epochs 100 --operator fno
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import os
import time
from dataclasses import fields, replace
from pathlib import Path

# против фрагментации CUDA-памяти (паритет с train_otno_local): NF на крупных AhmedML-мешах
# (грид до ~723^2) иначе падает OOM «Tried to allocate ...» при почти полной карте.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Гарантируем, что корень репозитория в sys.path при запуске как `python run/train.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config import TrainConfig
from models import SphereGINOFlow, SphereProjFlow  # noqa: F401  (используются в build_model)
from losses import sphere_constraint_loss, sphere_uniformity_loss, surrogate_data_loss
from losses import parcellation_ce_loss, dice_score
from run.nf_common import build_model, cnf_geo_forward, param_breakdown
from utils import set_seed, seeded_generator
from utils import diag as diagnostics
from utils.stab_log import StabLogger, grad_norm as stab_grad_norm
from utils.ahmedml_surface import AhmedMLSurfaceDataset, discover_runs


def parse_args() -> TrainConfig:
    """Argparse с дефолтами из :class:`TrainConfig`; возвращает заполненный конфиг.

    Приоритет: TrainConfig-дефолты < ``--config JSON`` < CLI-флаги (как в train_nf_cd).
    ``--config file.json`` (напр. сохранённый config.json прошлого рана) задаёт базу.
    """
    field_names = {f.name for f in fields(TrainConfig)}
    # 1) прочитать --config заранее -> база = TrainConfig-дефолты + файл
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args()
    d = TrainConfig()
    if known.config:
        with open(known.config) as f:
            file_over = json.load(f)
        bad = set(file_over) - field_names
        if bad:
            raise SystemExit(f"--config {known.config}: неизвестные поля {sorted(bad)}")
        d = replace(d, **file_over)
    # 2) argparse: дефолты = d (defaults+файл); переданные флаги переопределяют
    p = argparse.ArgumentParser(
        description="Train CNF->GINO on AhmedML boundary (pMean). Defaults from TrainConfig.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="JSON с полями TrainConfig (напр. config.json прошлого рана); "
                        "приоритет: defaults < config < CLI")
    # data
    p.add_argument("--runs", type=int, nargs="*", default=d.runs)
    p.add_argument("--n-points", type=int, default=d.n_points)
    p.add_argument("--dataset-root", default=d.dataset_root)
    p.add_argument("--field", default=d.field)
    p.add_argument("--cache-mode", choices=["subsampled", "full", "none"], default=d.cache_mode)
    p.add_argument("--coord-norm", choices=["per_sample", "global"], default=d.coord_norm,
                   help="per_sample (свой шар/образец) | global (единый шар по train, сохраняет размеры)")
    p.add_argument("--target-norm", choices=["per_sample", "global"], default=d.target_norm,
                   help="стандартизация таргета: per_sample (mean/std каждой формы, на тесте из ground truth) | global (по train, как OTNO)")
    p.add_argument("--val-frac", type=float, default=d.val_frac)
    p.add_argument("--split-dir", default=d.split_dir,
                   help="папка с train_ids.txt/val_ids.txt -> фикс. сплит (паритет с OTNO)")
    # model
    p.add_argument("--operator", choices=["fno", "sfno"], default=d.operator)
    p.add_argument("--latent-encoder", choices=["gino", "projector"], default=d.latent_encoder,
                   help="gino: обучаемый GNO; projector: фикс. билинейный splat/gather (дёшево по памяти)")
    p.add_argument("--out-channels", type=int, default=d.out_channels)
    p.add_argument("--normal-channels", type=int, default=d.normal_channels)
    p.add_argument("--equirect-height", type=int, default=d.equirect_height)
    p.add_argument("--equirect-width", type=int, default=d.equirect_width)
    p.add_argument("--expand-factor", type=float, default=d.expand_factor,
                   help="alpha: latent = n_sqrt^2, n_sqrt=ceil(sqrt(alpha*N)); 0/neg -> fixed H×W")
    p.add_argument("--latent-geometry", choices=["sphere", "torus", "circle"], default=d.latent_geometry)
    p.add_argument("--splat-kernel", choices=["bilinear", "gauss"], default=d.splat_kernel,
                   help="ядро projector splat/gather: bilinear (4 угла) | gauss (окрестность R=ceil(3σ), острее+плотнее)")
    p.add_argument("--splat-sigma", type=float, default=d.splat_sigma,
                   help="σ гауссова splat-ядра в ячейках грида (по умолч. 0.3)")
    p.add_argument("--sphere-grid", choices=["equiangular", "legendre-gauss", "lobatto"], default=d.sphere_grid,
                   help="широтная сетка сферы (splat+SHT): equiangular | legendre-gauss | lobatto (полюс-сгущение, аналог Chebyshev OTNO)")
    p.add_argument("--fno-modes", type=int, nargs=2, default=list(d.fno_modes))
    p.add_argument("--fno-hidden", type=int, default=d.fno_hidden)
    p.add_argument("--fno-layers", type=int, default=d.fno_layers)
    p.add_argument("--lifting-channels", type=int, default=d.lifting_channels)
    p.add_argument("--projection-channels", type=int, default=d.projection_channels)
    p.add_argument("--use-channel-mlp", action=argparse.BooleanOptionalAction, default=d.use_channel_mlp,
                   help="поточечный channel-MLP в блоках FNO (как в OTNO); --no-use-channel-mlp чтобы выключить")
    p.add_argument("--channel-mlp-expansion", type=float, default=d.channel_mlp_expansion,
                   help="ширина channel-MLP = expansion * hidden_channels (OTNO: 1.0)")
    p.add_argument("--norm", default=d.norm, help="group_norm | instance_norm | none")
    p.add_argument("--norm-groups", type=int, default=d.norm_groups)
    p.add_argument("--factorization", default=d.factorization, help="tucker | tt | cp | none")
    p.add_argument("--rank", type=float, default=d.rank)
    p.add_argument("--domain-padding", type=float, default=d.domain_padding,
                   help="доля паддинга грида перед FFT (OTNO=0.125); по умолч. без паддинга")
    p.add_argument("--gno-radius", type=float, default=d.gno_radius)
    # cnf
    p.add_argument("--map-type", choices=["ode", "mlp"], default=d.map_type)
    p.add_argument("--cnf-hidden-width", type=int, default=d.cnf_hidden_width)
    p.add_argument("--cnf-hidden-layers", type=int, default=d.cnf_hidden_layers)
    p.add_argument("--ode-steps", type=int, default=d.ode_steps)
    p.add_argument("--cnf-clip-radius", type=float, default=d.cnf_clip_radius,
                   help="проекция входа velocity-поля в шар радиуса R (ограничение дрейфа); 0 = выкл")
    p.add_argument("--ode-solver", default=d.ode_solver)
    p.add_argument("--use-adjoint", action="store_true", default=d.use_adjoint)
    p.add_argument("--cnf-offload-cpu", action="store_true", default=d.cnf_offload_cpu,
                   help="без adjoint: офлоад saved-активаций ОДУ в CPU-RAM (против OOM прямого backprop)")
    p.add_argument("--cnf-grad-points", type=int, default=d.cnf_grad_points,
                   help="direct backprop: граф CNF только для M случайных точек (0=все); forward всех для FNO")
    # loss weights
    p.add_argument("--w-data", type=float, default=d.w_data)
    p.add_argument("--w-sphere", type=float, default=d.w_sphere)
    p.add_argument("--w-sphere-joint", type=float, default=d.w_sphere_joint,
                   help="вес sphere только в joint-фазе (по умолч. = w_sphere)")
    p.add_argument("--w-unif", type=float, default=d.w_unif)
    p.add_argument("--unif-max-samples", type=int, default=d.unif_max_samples,
                   help="кап подвыборки точек для O(N^2) uniformity-лосса (больше -> сильнее/точнее расталкивание карты)")
    p.add_argument("--data-loss", choices=["rel_l2", "mse", "mae"], default=d.data_loss)
    p.add_argument("--task", choices=["regression", "parcellation"], default=d.task,
                   help="regression: поле+rel_l2; parcellation: классы+CE, метрика Dice (out-channels=число зон)")
    p.add_argument("--unif-kernel", choices=["inverse", "gaussian"], default=d.unif_kernel)
    # CNF-регуляризация (FFJORD/Finlay): гасит жёсткость поля -> adjoint не расходится.
    p.add_argument("--w-kinetic", type=float, default=d.w_kinetic,
                   help="вес kinetic-регуляризации CNF (mean_t E||phi||^2)")
    p.add_argument("--w-jac", type=float, default=d.w_jac,
                   help="вес Jacobian-Frobenius регуляризации CNF (Хатчинсон)")
    p.add_argument("--w-triplet", type=float, default=d.w_triplet,
                   help="вес триплет-лосса по полю (похожее давление -> рядом на сфере); 0=выкл")
    p.add_argument("--triplet-anchors", type=int, default=d.triplet_anchors)
    p.add_argument("--triplet-k", type=int, default=d.triplet_k)
    p.add_argument("--triplet-margin", type=float, default=d.triplet_margin)
    p.add_argument("--w-spec", type=float, default=d.w_spec,
                   help="вес спектр-штрафа: доля энергии таргета за модой --spec-modes на латенте (учит карту компактировать поле)")
    p.add_argument("--spec-modes", type=int, default=d.spec_modes,
                   help="порог мод для спектр-штрафа (обычно = fno-modes)")
    p.add_argument("--reg-n-points", type=int, default=d.reg_n_points,
                   help="подвыборка точек для регуляризации (0 -> все точки)")
    p.add_argument("--no-nan-guard", dest="nan_guard", action="store_false", default=d.nan_guard,
                   help="НЕ пропускать optimizer.step() при не-finite градиенте (по умолч. пропускаем)")
    # optim
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--warmup-epochs", type=int, default=d.warmup_epochs,
                   help="эпох разминки CNF: только sphere+unif(+рег), без FNO/data")
    p.add_argument("--warmup-points", type=int, default=d.warmup_points,
                   help="подвыборка точек для разминки CNF (0 = все; новая каждую эпоху)")
    p.add_argument("--cnf-lr-scale", type=float, default=d.cnf_lr_scale,
                   help="ЦЕЛЕВОЙ множитель lr CNF в joint-фазе (напр. 0.1): карта меняется медленно, FNO как есть")
    p.add_argument("--cnf-freeze-epochs", type=int, default=d.cnf_freeze_epochs,
                   help="joint-эпох с замороженной картой (lr_CNF=0, учится только FNO) — против срыва от шумового FNO-градиента")
    p.add_argument("--cnf-ramp-epochs", type=int, default=d.cnf_ramp_epochs,
                   help="joint-эпох плавной разморозки карты (lr_CNF 0 -> cnf_lr_scale)")
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--grad-clip", type=float, default=d.grad_clip)
    p.add_argument("--scheduler", choices=["cosine", "steplr"], default=d.scheduler)
    p.add_argument("--step-size", type=int, default=d.step_size, help="StepLR step (joint-эпохи)")
    p.add_argument("--gamma", type=float, default=d.gamma, help="StepLR gamma")
    # infra
    p.add_argument("--device", default=d.device, help="cpu | cuda | mps")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--log-dir", default=d.log_dir)
    p.add_argument("--log-every", type=int, default=d.log_every)
    p.add_argument("--ckpt-every", type=int, default=d.ckpt_every)
    p.add_argument("--verbose", action="store_true", default=d.verbose,
                   help="пер-сэмпл прогресс + тайминги стадий (CNF/splat/FNO/gather, backward)")
    p.add_argument("--diag", action="store_true", default=d.diag,
                   help="пер-шаг проверка finite на всех стадиях (forward/loss/grad/веса); стоп на первом NaN")
    p.add_argument("--w-occ", type=float, default=d.w_occ,
                   help="вес анти-комкующего штрафа заполняемости ячеек (0 = выкл)")
    p.add_argument("--preload", action="store_true", default=d.preload,
                   help="предзагрузка всего датасета на GPU (убирает стойлы загрузки; математику не меняет)")
    p.add_argument("--detect-anomaly", action="store_true", default=d.detect_anomaly,
                   help="обернуть backward в torch.autograd.set_detect_anomaly (op-уровневый traceback NaN; медленно)")

    p.add_argument("--stab-log", action=argparse.BooleanOptionalAction, default=d.stab_log,
                   help="лог устойчивости CNF в stab_log.jsonl; обучение не меняет")
    p.add_argument("--stab-every", type=int, default=d.stab_every)

    args = p.parse_args()
    # база d (defaults+файл); переопределяем полями, у которых есть CLI-флаг (unset флаг = default = d).
    cfg = replace(d, **{f.name: getattr(args, f.name) for f in fields(TrainConfig) if hasattr(args, f.name)})
    cfg.fno_modes = tuple(cfg.fno_modes)
    cfg.flow_dir = tuple(cfg.flow_dir)
    # "none" -> None для опциональных строковых параметров.
    if isinstance(cfg.norm, str) and cfg.norm.lower() == "none":
        cfg.norm = None
    if isinstance(cfg.factorization, str) and cfg.factorization.lower() == "none":
        cfg.factorization = None
    return cfg


def setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(log_dir / "train.log")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger


def grad_targets(model):
    """Подмодули для пер-частной проверки градиентов: (имя, модуль).

    NaN, локализованный в grad/cnf, указывает на CNF-путь (adjoint ОДУ или
    norm()-сингулярность sphere-лосса); в grad/fno — на FNO/data-путь.
    """
    tgs = [("grad/cnf", model.cnf)]
    if hasattr(model, "fno"):       # SphereProjFlow
        tgs.append(("grad/fno", model.fno))
    elif hasattr(model, "gino"):    # SphereGINOFlow
        tgs.append(("grad/gino", model.gino))
    return tgs


def build_hparams(cfg: TrainConfig, model) -> dict:
    """Плоский словарь всех гиперпараметров для TensorBoard HPARAMS.

    Включает явные пометки модели и backbone. Значения приводятся к
    скаляр/строка/bool (требование ``add_hparams``).
    """
    hp = {
        "model": type(model).__name__,
        "backbone": "SFNO" if cfg.operator == "sfno" else "FNO",
        "in_channels": int(model.in_channels),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }
    for f in fields(TrainConfig):
        v = getattr(cfg, f.name)
        if v is None:
            v = "none"
        elif isinstance(v, (list, tuple)):
            v = "x".join(str(x) for x in v)
        hp[f.name] = v
    return hp


def main() -> None:
    cfg = parse_args()
    if cfg.detect_anomaly:
        cfg.diag = True  # anomaly-детектор имеет смысл только вместе со структурным отчётом
    set_seed(cfg.seed)  # фиксируем все источники случайности

    log_dir = Path(cfg.log_dir) if cfg.log_dir else Path("logs") / time.strftime("%Y%m%d_%H%M%S")
    logger = setup_logging(log_dir)
    writer = SummaryWriter(log_dir=str(log_dir / "tb"))
    # резолвнутый конфиг (воспроизводимый, годится как --config) — паритет с train_nf_cd
    with open(log_dir / "config.json", "w") as f:
        json.dump(vars(cfg), f, indent=2, ensure_ascii=False)

    # авто-детект (паритет с train_nf_cd): cuda если есть, иначе cfg.device (обычно cpu).
    device = torch.device("cuda" if torch.cuda.is_available() else
                          (cfg.device if cfg.device != "cuda" else "cpu"))
    cfg.device = str(device)   # чтобы config.json отражал реальный девайс
    backbone = "SFNO" if cfg.operator == "sfno" else "FNO"
    logger.info("Map: %s | encoder: %s | backbone: %s", cfg.map_type, cfg.latent_encoder, backbone)
    logger.info("Config: %s", cfg)
    logger.info("Log dir: %s", log_dir.resolve())

    # ---- Data: train/val split по ранам ----
    runs = cfg.runs if cfg.runs is not None else discover_runs(cfg.dataset_root)
    if cfg.split_dir:
        # Фикс. сплит из файлов train_ids.txt/val_ids.txt (паритет с OTNO: их train.txt/test.txt).
        sd = Path(cfg.split_dir)
        _ids = lambda f: [int(x) for x in open(sd / f) if x.strip().isdigit()]
        train_runs, val_runs = _ids("train_ids.txt"), _ids("val_ids.txt")
    else:
        # Сплит train/val — ОДИН-В-ОДИН как в OTNO (train_otno_local): numpy default_rng(seed)
        # .permutation, round(val_frac*N). Так val-наборы совпадают -> сравнение честное.
        perm = np.random.default_rng(cfg.seed).permutation(runs)
        n_val = max(1, round(cfg.val_frac * len(perm))) if cfg.val_frac > 0 else 0
        val_runs = sorted(int(r) for r in perm[:n_val])
        train_runs = sorted(int(r) for r in perm[n_val:])

    ds_kwargs = dict(
        dataset_root=cfg.dataset_root, n_points=cfg.n_points,
        field=cfg.field, seed=cfg.seed, cache_mode=cfg.cache_mode,
        preload_device=(str(device) if cfg.preload and device.type == "cuda" else None),
        classification=(cfg.task == "parcellation"),
    )
    if cfg.coord_norm == "global":
        # Единый шар ПО TRAIN (сдвиг+масштаб), кэш в log_dir; применяем к train/val/test.
        cache_f = log_dir / "coord_norm.json"
        if cache_f.exists():
            cn = json.loads(cache_f.read_text())
            shift, scale = np.asarray(cn["shift"], np.float32), float(cn["scale"])
        else:
            from utils.ahmedml_surface import compute_global_coord_norm
            shift, scale = compute_global_coord_norm(cfg.dataset_root, train_runs)
            cache_f.write_text(json.dumps({"shift": shift.tolist(), "scale": scale}))
        logger.info("coord_norm=global (по train): shift=%s scale=%.4f", np.round(shift, 4).tolist(), scale)
        ds_kwargs.update(coord_norm="global", coord_shift=shift, coord_scale=scale)
    if cfg.target_norm == "global" and cfg.task != "parcellation":
        # Один mean/std таргета ПО TRAIN (пул всех точек), как p_mean/p_std у OTNO; кэш в log_dir.
        cache_t = log_dir / "target_norm.json"
        if cache_t.exists():
            tn = json.loads(cache_t.read_text())
            t_mean, t_std = float(tn["mean"]), float(tn["std"])
        else:
            from utils.ahmedml_surface import compute_global_target_norm
            t_mean, t_std = compute_global_target_norm(cfg.dataset_root, train_runs)
            cache_t.write_text(json.dumps({"mean": t_mean, "std": t_std}))
        logger.info("target_norm=global (по train): mean=%.6g std=%.6g", t_mean, t_std)
        ds_kwargs.update(target_norm="global", target_mean=t_mean, target_std=t_std)
    train_ds = AhmedMLSurfaceDataset(runs=train_runs, **ds_kwargs)
    # GINO батчит только при общей геометрии; раны разные -> batch_size=1.
    train_loader = DataLoader(
        train_ds, batch_size=1, shuffle=True, generator=seeded_generator(cfg.seed)
    )
    val_loader = None
    if val_runs:
        val_ds = AhmedMLSurfaceDataset(runs=val_runs, **ds_kwargs)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    logger.info(
        "Dataset: %d train / %d val runs, n_points=%s", len(train_runs), len(val_runs), cfg.n_points
    )

    # ---- Model ----
    model = build_model(cfg, device, logger)

    bd = param_breakdown(model)
    logger.info(
        "Model: %s[%s], in_channels=%d, trainable params=%d",
        type(model).__name__, cfg.latent_encoder, model.in_channels, bd["total"],
    )
    logger.info(
        "Params breakdown | map: %s | GNO: %s | FNO: %s%s | TOTAL: %s",
        f"{bd['nf']:,}", f"{bd['gno']:,}", f"{bd['fno']:,}",
        (f" | other: {bd['other']:,}" if bd["other"] else ""), f"{bd['total']:,}",
    )

    # Все параметры запуска в TensorBoard (текстом) — модель, backbone и весь конфиг.
    hparams = build_hparams(cfg, model)
    hparams.update(
        {"params_nf": bd["nf"], "params_gno": bd["gno"], "params_fno": bd["fno"]}
    )
    writer.add_text(
        "run/config",
        f"**model:** {hparams['model']}  \n**backbone:** {backbone}  \n"
        + "\n".join(f"- {k}: {v}" for k, v in hparams.items()),
    )

    # Оптимизатор: две param-группы (FNO и CNF) для two-timescale lr. В warmup обе на cfg.lr
    # (карта формируется на полном lr). При входе в joint lr CNF режется ×cnf_lr_scale, чтобы
    # прогретая карта менялась медленно и не ломалась под data-лоссом, пока FNO учится.
    # Косинус (как в OTNO) заводится при первой joint-эпохе; в warmup lr постоянный.
    cnf_ids = {id(p) for p in model.cnf.parameters()}
    fno_params = [p for p in model.parameters() if id(p) not in cnf_ids]
    cnf_params = [p for p in model.parameters() if id(p) in cnf_ids]
    optimizer = torch.optim.AdamW(
        [{"params": fno_params, "lr": cfg.lr}, {"params": cnf_params, "lr": cfg.lr}],
        weight_decay=cfg.weight_decay,
    )
    scheduler = None  # заводится при входе в joint (с уже урезанным lr CNF)

    def run_losses(batch, warmup=False):
        """Forward + части лосса. warmup=True: только CNF на sphere+unif(+рег), без FNO/data."""
        vertices = batch["vertices"].to(device)  # (1, N, 3) физ. координаты
        normals = batch["normals"].to(device)    # (1, N, 3) нормали
        if warmup:
            # Разминка: учим только карту (CNF) на геометрических лоссах (+ опц. спектр-штраф).
            tgt = batch["target"].to(device) if (cfg.w_spec > 0 or cfg.w_triplet > 0) else None
            _, geo, aux = cnf_geo_forward(model, vertices, normals, cfg.unif_kernel,
                                          warmup=True, warmup_points=cfg.warmup_points,
                                          occ_weight=cfg.w_occ,
                                          unif_t=cfg.unif_t, unif_max_samples=cfg.unif_max_samples,
                                          target=tgt, spec_modes=cfg.spec_modes,
                                          triplet_weight=cfg.w_triplet, triplet_anchors=cfg.triplet_anchors,
                                          triplet_k=cfg.triplet_k, triplet_margin=cfg.triplet_margin)
            l_sphere, l_unif = geo["sphere"], geo["unif"]
            l_kin, l_jac, l_spec = geo["kinetic"], geo["jac"], geo["spec"]
            total = (cfg.w_occ * geo["occ"] + cfg.w_sphere * l_sphere + cfg.w_unif * l_unif
                     + cfg.w_kinetic * l_kin + cfg.w_jac * l_jac + cfg.w_spec * l_spec
                     + cfg.w_triplet * geo["trip"])
            nanv = aux["flowed_points"].new_full((), float("nan"))   # data-метрики неактивны
            parts = {"total": total, "data": nanv, "sphere": l_sphere, "unif": l_unif,
                     "kinetic": l_kin, "jac": l_jac, "spec": l_spec, "occ": geo["occ"],
                     "trip": geo["trip"],
                     "relmse": nanv, "rmse": nanv, "relL2": nanv, "dice": nanv}
            return total, parts, {"flowed_points": aux["flowed_points"]}
        target = batch["target"].to(device)      # (1, N, 1): float (регрессия) | long (парцелляция)
        pred, geo, aux = cnf_geo_forward(model, vertices, normals, cfg.unif_kernel,
                                         occ_weight=cfg.w_occ,
                                         unif_t=cfg.unif_t, unif_max_samples=cfg.unif_max_samples,
                                         target=(target if (cfg.w_spec > 0 or cfg.w_triplet > 0) else None),
                                         spec_modes=cfg.spec_modes,
                                         triplet_weight=cfg.w_triplet, triplet_anchors=cfg.triplet_anchors,
                                         triplet_k=cfg.triplet_k, triplet_margin=cfg.triplet_margin)
        l_sphere, l_unif, l_kin, l_jac = geo["sphere"], geo["unif"], geo["kinetic"], geo["jac"]
        w_sph = cfg.w_sphere_joint if cfg.w_sphere_joint is not None else cfg.w_sphere
        nanv = pred.new_full((), float("nan"))
        if cfg.task == "parcellation":
            # Классификация: CE по вершинам (фон=0 игнор), метрика — Dice по реальным зонам.
            l_data = parcellation_ce_loss(pred, target, ignore_index=0)
            with torch.no_grad():
                dice = dice_score(pred, target, num_classes=cfg.out_channels, ignore_index=0)[0]
            relmse = rmse = relL2 = nanv
        else:
            # Регрессия: rel_l2 + метрики OTNO-формата (relMSE/физ. RMSE/relative L2).
            l_data = surrogate_data_loss(pred, target, kind=cfg.data_loss)
            dice = nanv
            with torch.no_grad():
                pr = pred.detach().reshape(-1)
                yv = target.reshape(-1)
                ts = batch["target_std"].to(device).flatten()[0]
                tm = batch["target_mean"].to(device).flatten()[0]
                mse = (pr - yv).pow(2).mean()
                relmse = mse / yv.pow(2).mean().clamp_min(1e-8)
                pred_p, true_p = pr * ts + tm, yv * ts + tm
                relL2 = torch.linalg.norm(pred_p - true_p) / torch.linalg.norm(true_p).clamp_min(1e-8)
                rmse = mse.sqrt() * ts
        total = (cfg.w_occ * geo["occ"] + cfg.w_data * l_data + w_sph * l_sphere + cfg.w_unif * l_unif
                 + cfg.w_kinetic * l_kin + cfg.w_jac * l_jac + cfg.w_spec * geo["spec"]
                 + cfg.w_triplet * geo["trip"])
        return total, {"total": total, "data": l_data, "sphere": l_sphere, "unif": l_unif,
                       "kinetic": l_kin, "jac": l_jac, "spec": geo["spec"], "occ": geo["occ"],
                       "trip": geo["trip"],
                       "relmse": relmse, "rmse": rmse, "relL2": relL2, "dice": dice}, aux

    @torch.no_grad()
    def evaluate(loader) -> dict:
        model.eval()
        sums = {"total": 0.0, "data": 0.0, "sphere": 0.0, "unif": 0.0,
                "kinetic": 0.0, "jac": 0.0, "relmse": 0.0, "rmse": 0.0, "relL2": 0.0, "dice": 0.0}
        for batch in loader:
            _, parts, _ = run_losses(batch)
            for k in sums:
                sums[k] += parts[k].item()
        model.train()
        return {k: v / len(loader) for k, v in sums.items()}

    @torch.no_grad()
    def warmup_geo_val(loader):
        """Гео-валидация в warmup: sphere/unif на held-out ранах (только CNF, подвыборка).

        Через общий cnf_geo_forward с unif_t/unif_max_samples — как в train_nf_cd (паритет)."""
        model.eval()
        s = u = 0.0
        for batch in loader:
            v = batch["vertices"].to(device)
            _, geo, _ = cnf_geo_forward(model, v, None, cfg.unif_kernel, warmup=True,
                                        warmup_points=cfg.warmup_points, occ_weight=cfg.w_occ,
                                        unif_t=cfg.unif_t, unif_max_samples=cfg.unif_max_samples)
            s += float(geo["sphere"]); u += float(geo["unif"])
        model.train()
        return s / len(loader), u / len(loader)

    # ---- Train loop ----
    global_step = 0
    maximize = (cfg.task == "parcellation")     # Dice: больше=лучше; relL2: меньше=лучше
    best_metric = float("-inf") if maximize else float("inf")  # val (relL2 или Dice), иначе train/total
    stop = False  # диагностика выставит при первом не-finite, чтобы остановить обучение
    total_epochs = cfg.warmup_epochs + cfg.epochs   # --epochs = только полные (joint) эпохи; warmup сверху
    # учёт пиковой GPU-памяти и wall-clock (паритет с train_nf_cd)
    def peak_gb():
        return torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_train_start = time.perf_counter()
    joint_time_sum = 0.0
    joint_epochs = 0
    stab = None
    if cfg.stab_log:
        _gen = torch.Generator().manual_seed(0)
        _pv = train_ds[0]["vertices"]
        _pi = torch.randperm(_pv.shape[0], generator=_gen)[:4096]
        stab = StabLogger(log_dir, model.cnf, _pv[_pi].unsqueeze(0).float().to(device),
                          cfg.stab_every, cfg.grad_clip)
        logger.info("stab-log: %s, проба %d точек, каждые %d шагов", log_dir / "stab_log.jsonl",
                    int(_pi.numel()), cfg.stab_every)
    for epoch in range(1, total_epochs + 1):
        is_warmup = epoch <= cfg.warmup_epochs   # разминка CNF (только sphere+unif+рег, без FNO/data)
        if epoch == cfg.warmup_epochs + 1:       # вход в joint: режем lr CNF, заводим косинус
            optimizer.param_groups[1]["lr"] = cfg.lr * cfg.cnf_lr_scale
            if cfg.scheduler == "steplr":
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.step_size, gamma=cfg.gamma)
            else:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
            logger.info("Вход в joint: lr FNO=%.2e, lr карты target=%.2e (scale %g, freeze %d, ramp %d)",
                        cfg.lr, cfg.lr * cfg.cnf_lr_scale, cfg.cnf_lr_scale,
                        cfg.cnf_freeze_epochs, cfg.cnf_ramp_epochs)
        if not is_warmup:  # расписание разморозки карты в joint: freeze -> линейный ramp -> target
            _jep = epoch - cfg.warmup_epochs           # 1..cfg.epochs
            _F, _R = cfg.cnf_freeze_epochs, cfg.cnf_ramp_epochs
            _mult = 0.0 if _jep <= _F else (1.0 if _jep > _F + _R else (_jep - _F) / max(_R, 1))
            # lr_CNF = (scheduler-lr FNO) × target-scale × множитель; ставим в начале эпохи (после scheduler-шага пред. эпохи)
            optimizer.param_groups[1]["lr"] = optimizer.param_groups[0]["lr"] * cfg.cnf_lr_scale * _mult
            if (_F > 0 or _R > 0) and _jep <= _F + _R + 1:
                logger.info("  joint эп %d/%d: lr_CNF=%.2e (mult %.2f)", _jep, cfg.epochs,
                            optimizer.param_groups[1]["lr"], _mult)
        model.train()
        epoch_sums = {"total": 0.0, "data": 0.0, "sphere": 0.0, "unif": 0.0,
                      "kinetic": 0.0, "jac": 0.0, "spec": 0.0, "occ": 0.0, "trip": 0.0,
                      "relmse": 0.0, "rmse": 0.0, "relL2": 0.0, "dice": 0.0}
        n_skipped = 0  # шаги, пропущенные NaN-guard'ом
        t0 = time.time()

        n_train = len(train_loader)
        for si, batch in enumerate(train_loader, 1):
            run_id = int(batch["run"][0]) if "run" in batch else -1
            total, parts, aux = run_losses(batch, warmup=is_warmup)
            optimizer.zero_grad()
            if cfg.verbose and torch.cuda.is_available():
                torch.cuda.synchronize()
            tb = time.time()

            if cfg.diag:
                # --- backward (опц. под anomaly-детектором: op-уровневый traceback) ---
                try:
                    if cfg.detect_anomaly:
                        with torch.autograd.set_detect_anomaly(True):
                            total.backward()
                    else:
                        total.backward()
                except RuntimeError as e:
                    logger.error(
                        "[DIAG] anomaly-детектор сработал в backward (epoch %d step %d/%d run %d):\n%s",
                        epoch, si, n_train, run_id, e,
                    )
                    stop = True
                    break

                # Цепочка forward+loss (стадии модели из aux + части лосса).
                # В warmup parts["data"] = намеренная заглушка nan (data-лосс неактивен) —
                # НЕ проверяем её, иначе --diag ложно стопит на первом warmup-шаге.
                rows = list(aux.get("diag_rows", []))
                _lk = ("sphere", "unif", "total") if is_warmup else ("data", "sphere", "unif", "total")
                rows += [diagnostics.tensor_row(f"loss_{k}", parts[k]) for k in _lk]
                # Градиенты ДО clip: clip с NaN-градиентом отравляет все остальные.
                grows = [diagnostics.grad_row(nm, mod) for nm, mod in grad_targets(model)]
                grows.append(diagnostics.grad_row("grad/all", model))

                bad_fwd = diagnostics.first_bad(rows)
                bad_grad = diagnostics.first_bad(grows)

                # Компактная строка траектории — видеть, как величины растут перед взрывом.
                gall = grows[-1]
                logger.info(
                    "[diag e%d s%d/%d run%d] |flowed|=[%.2e,%.2e] polefrac=%.2f latmax=%.0f° "
                    "grad|norm=%.2e grad|max=%.2e | data=%.3e sphere=%.3e unif=%.3e total=%.3e",
                    epoch, si, n_train, run_id,
                    aux.get("flowed_min_norm", float("nan")), aux.get("flowed_max_norm", float("nan")),
                    aux.get("flowed_pole_frac", float("nan")), aux.get("flowed_lat_absmax_deg", float("nan")),
                    gall["norm"], gall["max"],
                    parts["data"].item(), parts["sphere"].item(),
                    parts["unif"].item(), parts["total"].item(),
                )

                if bad_fwd is not None:
                    logger.error(
                        "[DIAG] НЕ-FINITE в forward/loss (epoch %d step %d/%d run %d). "
                        "Первая плохая стадия: %s\n%s\n  |flowed| min=%.3e max=%.3e",
                        epoch, si, n_train, run_id, bad_fwd, diagnostics.fmt(rows),
                        aux.get("flowed_min_norm", float("nan")), aux.get("flowed_max_norm", float("nan")),
                    )
                    stop = True
                    break
                if bad_grad is not None:
                    logger.error(
                        "[DIAG] forward/loss КОНЕЧНЫ, но ГРАДИЕНТ не-finite "
                        "(epoch %d step %d/%d run %d). Первый плохой: %s\n%s\n"
                        "  -> backward-нестабильность: adjoint ОДУ или norm()-сингулярность "
                        "sphere-лосса (|flowed| min=%.3e).",
                        epoch, si, n_train, run_id, bad_grad, diagnostics.fmt(grows),
                        aux.get("flowed_min_norm", float("nan")),
                    )
                    stop = True
                    break

                # Градиенты конечны -> clip + step, затем проверяем веса.
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                prows = [diagnostics.param_row("param/all", model)]
                if diagnostics.first_bad(prows) is not None:
                    logger.error(
                        "[DIAG] веса стали не-finite ПОСЛЕ step при конечном grad "
                        "(epoch %d step %d/%d run %d).\n%s",
                        epoch, si, n_train, run_id, diagnostics.fmt(prows),
                    )
                    stop = True
                    break
            else:
                total.backward()
                gn_cnf = stab_grad_norm(model.cnf.parameters()) if stab is not None else 0.0
                if cfg.grad_clip:
                    # clip_grad_norm_ возвращает ДО-clip норму; NaN/inf в граде -> норма не-finite.
                    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    step_finite = bool(torch.isfinite(gnorm))
                else:
                    step_finite = all(
                        torch.isfinite(p.grad).all().item()
                        for p in model.parameters() if p.grad is not None
                    )
                # NaN-guard: при не-finite граде шаг пропускаем (веса не травим);
                # грады обнулятся в начале следующей итерации.
                if step_finite or not cfg.nan_guard:
                    optimizer.step()
                else:
                    n_skipped += 1
                if stab is not None:
                    gn_all = float(gnorm) if cfg.grad_clip else gn_cnf
                    stab.step(epoch, si, run_id, is_warmup, parts, gn_cnf, gn_all,
                              not (step_finite or not cfg.nan_guard),
                              aux["flowed_points"], batch)

            if cfg.verbose:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tm = aux.get("timings", {})
                stages = " ".join(
                    f"{k}={v:.2f}s" for k, v in tm.items() if k in ("cnf", "splat", "fno", "gather", "gino")
                )
                logger.info(
                    "  [train %d/%d] N=%d | %s | bwd=%.2fs | loss=%.3e",
                    si, n_train, aux["flowed_points"].shape[1], stages,
                    time.time() - tb, parts["total"].item(),
                )

            for k in epoch_sums:
                writer.add_scalar(f"train_step/{k}", parts[k].item(), global_step)
                epoch_sums[k] += parts[k].item()
            global_step += 1

        if stop:
            logger.error("[DIAG] обучение остановлено на первом не-finite (epoch %d). "
                         "Отчёт выше показывает точную стадию.", epoch)
            break

        n_batches = len(train_loader)
        train_means = {k: v / n_batches for k, v in epoch_sums.items()}
        if stab is not None:
            _ss = stab.end_epoch(epoch, is_warmup)
            logger.info("[stab e%d] gn_mean %.3e gn_max %.3e clip %.2f skipped %d | vmax %.3e "
                        "jfro_p99 %.3e dt*J_p99 %.3f dt*J_max %.3f | probe_nonfinite %.3f param_absmax %.3e",
                        epoch, _ss["gn_mean"], _ss["gn_max"], _ss["clip_frac"], _ss["skipped"],
                        _ss["vmax"], _ss["jfro_p99"], _ss["dt_jfro_p99"], _ss["dt_jfro_max"],
                        _ss["probe_nonfinite"], _ss["param_absmax"])
        dt = time.time() - t0

        if is_warmup:
            # --- разминка: TB под префиксом warmup/, lr постоянный (cfg.lr), без best/ckpt ---
            for k in ("total", "sphere", "unif", "kinetic", "jac", "spec", "occ", "trip"):
                writer.add_scalar(f"warmup/{k}", train_means[k], epoch)
            # гео-валидация: sphere/unif карты на held-out ранах (только CNF)
            val_s, val_u = (warmup_geo_val(val_loader) if val_loader is not None
                            else (float("nan"), float("nan")))
            writer.add_scalar("warmup/val_sphere", val_s, epoch)
            writer.add_scalar("warmup/val_unif", val_u, epoch)
            if epoch % cfg.log_every == 0:
                msg = ("warmup %3d/%d [CNF] | total %.4e (sphere %.4e, unif %.4e, occ %.4e)"
                       % (epoch, cfg.warmup_epochs, train_means["total"],
                          train_means["sphere"], train_means["unif"], train_means["occ"]))
                if model.regularize:
                    msg += " (kin %.3e, jac %.3e)" % (train_means["kinetic"], train_means["jac"])
                if cfg.w_triplet > 0:
                    msg += " (trip %.4e)" % train_means["trip"]
                if cfg.w_spec > 0:
                    msg += " (spec %.4e)" % train_means["spec"]
                msg += " | val sphere %.4e unif %.4e" % (val_s, val_u)
                if n_skipped:
                    msg += " | nan-skip %d/%d" % (n_skipped, n_train)
                msg += " | %.2fs" % dt
                logger.info(msg)
            continue

        # --- полная (joint) эпоха: индекс 1..cfg.epochs, косинус lr по полным эпохам ---
        joint_ep = epoch - cfg.warmup_epochs
        scheduler.step()

        for k, v in train_means.items():
            writer.add_scalar(f"train/{k}", v, joint_ep)
        writer.add_scalar("train/lr", scheduler.get_last_lr()[0], joint_ep)        # FNO
        writer.add_scalar("train/lr_cnf", scheduler.get_last_lr()[1], joint_ep)    # CNF (×scale)
        writer.add_scalar("train/epoch_s", dt, joint_ep)
        writer.add_scalar("train/gpu_mem_gb", peak_gb(), joint_ep)   # пик аллокации за ран (монотонно)
        joint_time_sum += dt
        joint_epochs += 1

        val_means = None
        if val_loader is not None and (
            joint_ep == 1 or joint_ep % cfg.log_every == 0 or joint_ep == cfg.epochs
        ):
            val_means = evaluate(val_loader)
            for k, v in val_means.items():
                writer.add_scalar(f"val/{k}", v, joint_ep)

        if joint_ep % cfg.log_every == 0:
            msg = (
                "epoch %4d/%d | train total %.4e (data %.4e, sphere %.4e, unif %.4e)"
                % (joint_ep, cfg.epochs, train_means["total"], train_means["data"],
                   train_means["sphere"], train_means["unif"])
            )
            if model.regularize:
                msg += " (kin %.3e, jac %.3e)" % (train_means["kinetic"], train_means["jac"])
            if cfg.w_triplet > 0:
                msg += " (trip %.4e)" % train_means["trip"]
            if cfg.w_spec > 0:
                msg += " (spec %.4e)" % train_means["spec"]
            if cfg.task == "parcellation":
                msg += " | train Dice %.4f" % train_means["dice"]
                if val_means is not None:
                    msg += " | val Dice %.4f" % val_means["dice"]
            else:
                # Метрики OTNO-формата (relmse/relL2/rmse) — отдельно train и val, для сравнения.
                msg += " | train relmse %.4e relL2 %.4e" % (train_means["relmse"], train_means["relL2"])
                if val_means is not None:
                    msg += " | val relmse %.4e relL2 %.4e rmse %.4e" % (
                        val_means["relmse"], val_means["relL2"], val_means["rmse"])
            if n_skipped:
                msg += " | nan-skip %d/%d" % (n_skipped, n_train)
            msg += " | %.2fs" % dt
            logger.info(msg)

        # лучшая модель: по val/relL2 (физ., = заголовочная метрика, как у OTNO) если есть
        # валидация, иначе по train/total. Так Best metric в логе = то, что репортим.
        if cfg.task == "parcellation":
            cur_metric = val_means["dice"] if val_means is not None else -train_means["total"]
        else:
            cur_metric = val_means["relL2"] if val_means is not None else train_means["total"]
        improved = cur_metric > best_metric if maximize else cur_metric < best_metric
        if improved:
            best_metric = cur_metric
            torch.save(
                {"epoch": joint_ep, "model": model.state_dict(), "cfg": vars(cfg),
                 "metric": best_metric},
                log_dir / "checkpoint_best.pt",
            )

        if joint_ep % cfg.ckpt_every == 0:
            torch.save(
                {"epoch": joint_ep, "model": model.state_dict(), "cfg": vars(cfg)},
                log_dir / f"checkpoint_{joint_ep}.pt",
            )

    # ---- финальный чекпойнт (всегда, в т.ч. чистый warmup) + HPARAMS + summary ----
    if not stop:
        torch.save({"epoch": cfg.epochs, "model": model.state_dict(), "cfg": vars(cfg)},
                   log_dir / "checkpoint_last.pt")
        peak = peak_gb()
        total_train_s = time.perf_counter() - t_train_start
        mean_epoch_s = joint_time_sum / max(joint_epochs, 1)
        throughput = len(train_loader) / mean_epoch_s if mean_epoch_s > 0 else 0.0
        # сводка производных величин (паритет с train_nf_cd summary.json)
        summary = {"n_params": bd["total"], "n_params_cnf": bd["nf"], "n_params_fno": bd["fno"],
                   "peak_gpu_mem_gb": round(peak, 3), "total_train_s": round(total_train_s, 1),
                   "mean_epoch_s": round(mean_epoch_s, 2), "throughput_samples_s": round(throughput, 3),
                   "best_metric": best_metric, "epochs_run": min(joint_epochs, cfg.epochs),
                   "n_train": len(train_loader)}
        if cfg.epochs > 0:   # при чистом warmup (epochs=0) data-метрик нет — HPARAMS пропускаем
            final_train = train_means
            final_val = evaluate(val_loader) if val_loader is not None else {}
            metric_dict = {"hparam/train_total": final_train["total"], "hparam/train_data": final_train["data"],
                           "hparam/peak_gpu_mem_gb": peak, "hparam/total_train_s": total_train_s,
                           "hparam/throughput_samples_s": throughput}
            if final_val:
                metric_dict["hparam/val_relL2"] = final_val["relL2"]
                metric_dict["hparam/best_val_relL2"] = best_metric
                summary["best_val_relL2"] = best_metric
                summary.update({f"val_{k}": v for k, v in final_val.items()})
            else:
                metric_dict["hparam/best_train_total"] = best_metric
            writer.add_hparams(hparams, metric_dict)
        with open(log_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info("summary -> %s | peak GPU mem %.2f GB | train %.1f min (%.1fs/ep, %.2f cars/s)",
                    log_dir / "summary.json", peak, total_train_s / 60, mean_epoch_s, throughput)

    writer.close()
    if stop:
        logger.error("Остановлено диагностикой (не-finite). Артефакты в %s", log_dir.resolve())
    elif cfg.epochs == 0:
        logger.info("Готово (чистый warmup). Чекпойнт: checkpoint_last.pt. Артефакты в %s", log_dir.resolve())
    else:
        logger.info("Done. Best metric: %.4e (checkpoint_best + last). Артефакты в %s",
                    best_metric, log_dir.resolve())


if __name__ == "__main__":
    main()
