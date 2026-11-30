"""Общая часть обучения NF: forward поля (CNF->splat->FNO->gather) + геометрические/
регуляризационные лоссы. Вынесено дословно из run/train.py::run_losses, чтобы обучение
на давление (поле) и на скаляр (drag Cd) использовали ОДИН и тот же код — различаются
только data-лоссом и метриками.

Cd-обучение: берёт `pred` (поле) из этой функции и делает `pred.mean()` -> скаляр.
"""
from __future__ import annotations

import logging
import math

import torch

from losses import sphere_constraint_loss, sphere_uniformity_loss, triplet_field_loss
from models import EndpointMLP, MeshCNF, SphereGINOFlow, SphereProjFlow, TimeDependentVelocityMLP


def _count_params(module) -> int:
    """Число обучаемых параметров модуля (0 для None)."""
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def load_pretrained_map(model, ck_path):
    """Load only the surface map. Strict loading also catches ODE/MLP mismatches."""
    checkpoint = torch.load(ck_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    map_state = {k.removeprefix("cnf."): v for k, v in state.items() if k.startswith("cnf.")}
    model.cnf.load_state_dict(map_state, strict=True)
    print(f"[map-init] loaded {ck_path}: {len(map_state)} map tensors", flush=True)
    return model


def param_breakdown(model) -> dict:
    """Разбивка числа параметров по частям: NF (CNF), GNO, FNO + total.

    * NF  — поток CNF (``model.cnf``);
    * GNO — входной и выходной графовые операторы (``gino.gno_in`` + ``gino.gno_out``);
    * FNO — латентный оператор и его lifting/projection
      (``gino.fno_blocks`` + ``gino.lifting`` + ``gino.projection``).
    """
    nf = _count_params(getattr(model, "cnf", None))
    gino = getattr(model, "gino", None)
    if gino is not None:                              # SphereGINOFlow
        gno = _count_params(getattr(gino, "gno_in", None)) + _count_params(getattr(gino, "gno_out", None))
        fno = (
            _count_params(getattr(gino, "fno_blocks", None))
            + _count_params(getattr(gino, "lifting", None))
            + _count_params(getattr(gino, "projection", None))
        )
    else:                                             # SphereProjFlow: FNO напрямую, GNO нет
        gno = 0
        fno = _count_params(getattr(model, "fno", None))
    total = _count_params(model)
    return {"nf": nf, "gno": gno, "fno": fno, "other": total - nf - gno - fno, "total": total}


def build_model(cfg, device, logger: logging.Logger | None = None):
    """Единый билд модели CNF->(GNO|splat)->FNO из TrainConfig — общий для обучения на
    поле (run/train.py) и на скаляр Cd (run/train_nf_cd.py), чтобы конфиг модели не дрейфовал.

    ``cfg.cd_head``/``cfg.flow_dir`` активны только в projector-ветке (SphereProjFlow):
    домножают входной грид на splat(n·flow_dir) и mean-pool выход -> скаляр Cd (паритет с OTNO).
    """
    log = logger or logging.getLogger("train")
    spatial_dim = 2 if cfg.latent_geometry == "circle" else 3
    hidden_dims = (cfg.cnf_hidden_width,) * cfg.cnf_hidden_layers
    if cfg.map_type == "mlp":
        if cfg.latent_encoder != "projector":
            raise ValueError("The GINO encoder requires an inverse map. Use --latent-encoder projector for the MLP.")
        if cfg.w_kinetic or cfg.w_jac:
            raise ValueError("Velocity regularization requires --map-type ode.")
        if cfg.stab_log:
            raise ValueError("For the direct MLP, disable ODE stability logging with --no-stab-log.")
        cnf = EndpointMLP(spatial_dim, hidden_dims)
        log.info("Direct endpoint MLP: hidden layers %s", hidden_dims)
    elif cfg.map_type == "ode":
        velocity = TimeDependentVelocityMLP(
            spatial_dim=spatial_dim, hidden_dims=hidden_dims,
            time_embedding_dim=cfg.cnf_time_embed_dim,
            clip_radius=float(getattr(cfg, "cnf_clip_radius", 3.0)),
        )
        log.info("CNF velocity clip_radius = %g (0 = выкл)", velocity.clip_radius)
        cnf = MeshCNF(
            velocity_net=velocity, solver=cfg.ode_solver, num_ode_steps=cfg.ode_steps,
            use_adjoint=cfg.use_adjoint, reg_n_points=cfg.reg_n_points,
        )
    else:
        raise ValueError(f"Unknown map type: {cfg.map_type!r}")
    # Вход = 3 физ. координаты || 3 координаты после CNF || normal_channels нормали.
    common = dict(
        out_channels=cfg.out_channels,
        normal_channels=cfg.normal_channels,
        equirect_height=cfg.equirect_height,
        equirect_width=cfg.equirect_width,
        expand_factor=(cfg.expand_factor if cfg.expand_factor and cfg.expand_factor > 0 else None),
        latent_geometry=cfg.latent_geometry,
        fno_n_modes=tuple(cfg.fno_modes),
        fno_hidden_channels=cfg.fno_hidden,
        fno_n_layers=cfg.fno_layers,
        use_channel_mlp=cfg.use_channel_mlp,
        channel_mlp_expansion=cfg.channel_mlp_expansion,
        channel_mlp_dropout=cfg.channel_mlp_dropout,
        norm=cfg.norm,
        norm_groups=cfg.norm_groups,
        factorization=cfg.factorization,
        rank=cfg.rank,
        cnf=cnf,
    )
    if cfg.latent_encoder == "projector":
        # CNF -> фикс. билинейный splat -> FNO -> gather (без GNO; память O(N + H·W)).
        model = SphereProjFlow(**common, operator=cfg.operator,
                               sphere_grid=cfg.sphere_grid,
                               lifting_channels=cfg.lifting_channels,
                               projection_channels=cfg.projection_channels,
                               domain_padding=cfg.domain_padding,
                               cd_head=cfg.cd_head, flow_dir=tuple(cfg.flow_dir),
                               cd_cross_normal=cfg.cd_cross_normal).to(device)
        model.splat_kernel = cfg.splat_kernel   # bilinear | gauss (projector splat/gather ядро)
        model.splat_sigma = cfg.splat_sigma
    else:
        # CNF -> обучаемый GNO_in -> FNO -> GNO_out.
        model = SphereGINOFlow(
            operator=cfg.operator,
            in_gno_radius=cfg.gno_radius,
            out_gno_radius=cfg.gno_radius,
            **common,
        ).to(device)
    model.profile = cfg.verbose  # включает тайминги стадий внутри forward
    model.diag = cfg.diag        # включает пер-стадийные finite-проверки внутри forward
    # CNF-регуляризация поддержана только в projector (там CNF отдаёт reg из forward).
    reg_requested = cfg.w_kinetic > 0 or cfg.w_jac > 0
    model.regularize = reg_requested and isinstance(model, SphereProjFlow)
    if isinstance(cnf, MeshCNF):
        cnf.offload_cpu = cfg.cnf_offload_cpu  # офлоад активаций ОДУ в CPU-RAM (только direct backprop)
    model.grad_points = cfg.cnf_grad_points          # граф CNF только для M точек (direct backprop)
    if reg_requested and not isinstance(model, SphereProjFlow):
        log.warning("CNF-регуляризация реализована только для projector; для %s отключена.",
                    type(model).__name__)
    if model.regularize:
        log.info("CNF-регуляризация ВКЛ: w_kinetic=%g, w_jac=%g, reg_n_points=%d",
                 cfg.w_kinetic, cfg.w_jac, cfg.reg_n_points)
    return model


def field_highpass_loss(model, flowed, field, spec_modes):
    """Доля энергии таргет-поля ЗА модой spec_modes на латент-гриде (через карту flowed).
    Сплат поля билинейно (нормировка на плотность), rfft2, high-pass доля. Дифференцируемо по
    позициям flowed -> обучает CNF компактировать поле; FNO не участвует. field: (B,N,1)|(B,N)."""
    B, N = flowed.shape[0], flowed.shape[1]
    if model.expand_factor:
        H = W = max(2, math.ceil(math.sqrt(model.expand_factor * N)))
    else:
        H, W = model.equirect_height, model.equirect_width
    losses = []
    for b in range(B):
        vv, uu, wr, wc = model._coords(flowed[b], H, W)
        p = field[b].reshape(-1, 1)
        num = model._splat(p, vv, uu, H, W, wr, wc)[0]                 # (H, W)
        den = model._splat(torch.ones_like(p), vv, uu, H, W, wr, wc)[0]
        occ = den > 1e-6
        P = torch.where(occ, num / den.clamp_min(1e-9), num.new_zeros(()))
        P = torch.where(occ, P, P[occ].mean())                        # пустые -> среднее (без edge)
        P = P - P.mean()
        Fk = torch.fft.rfft2(P)
        pw = Fk.real ** 2 + Fk.imag ** 2                              # (H, W//2+1)
        ky = torch.fft.fftfreq(H, d=1.0, device=P.device) * H
        kx = torch.fft.rfftfreq(W, d=1.0, device=P.device) * W
        kr = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        losses.append(pw[kr > spec_modes].sum() / pw.sum().clamp_min(1e-12))
    return torch.stack(losses).mean()


def occupancy_penalty(model, flowed_b):
    """Мягкая заполняемость ячеек: штраф mean(relu(масса-1)^2) — анти-комкование на
    масштабе ячейки (невидимом для ядрового unif). Дифференцируем через билинейные веса."""
    import math as _m
    n = flowed_b.shape[0]
    if model.expand_factor:
        H = W = max(2, int(_m.ceil(_m.sqrt(model.expand_factor * n))))
    else:
        H, W = model.equirect_height, model.equirect_width
    v, u, wr, wc = model._coords(flowed_b, H, W)
    gw = flowed_b.new_zeros(H * W)
    for flat, w in model._neighbors(v, u, H, W, wr, wc):
        gw = gw.index_add(0, flat, w)
    over = torch.relu(gw - 1.0)
    return (over * over).mean()


def cnf_geo_forward(model, vertices, normals, unif_kernel="gaussian",
                    warmup=False, warmup_points=0, unif_t=2.0, unif_max_samples=2048,
                    target=None, spec_modes=32, occ_weight=0.0,
                    triplet_weight=0.0, triplet_anchors=2048, triplet_k=16, triplet_margin=0.2):
    """Forward + геом/reg-лоссы (sphere, unif, kinetic, jacobian) — как в field run_losses.

    warmup=True: только CNF (без FNO/поля), pred=None, подвыборка warmup_points.
    Возвращает ``(pred_field | None, geo_parts, aux)`` где
    geo_parts = {"sphere","unif","kinetic","jac"}, aux содержит "flowed_points".
    """
    if warmup:
        v, p = vertices, target
        if warmup_points and v.shape[1] > warmup_points:
            idx = torch.randperm(v.shape[1], device=v.device)[:warmup_points]
            v = v[:, idx, :]
            if p is not None:
                p = p[:, idx, :]
        if model.regularize:
            flowed, _ld, reg = model.cnf(v, return_reg=True)
            l_kin, l_jac = reg["kinetic"], reg["jacobian"]
        else:
            flowed, _ld = model.cnf(v)
            l_kin = l_jac = flowed.new_zeros(())
        l_sphere = sphere_constraint_loss(flowed)
        l_unif = sphere_uniformity_loss(flowed, max_samples=unif_max_samples, kernel=unif_kernel, t=unif_t)
        l_spec = field_highpass_loss(model, flowed, p, spec_modes) if p is not None else flowed.new_zeros(())
        l_occ = occupancy_penalty(model, flowed[0]) if occ_weight else flowed.new_zeros(())
        l_trip = (triplet_field_loss(flowed, p, triplet_anchors, triplet_k, triplet_margin)
                  if (triplet_weight and p is not None) else flowed.new_zeros(()))
        return None, {"sphere": l_sphere, "unif": l_unif, "kinetic": l_kin, "jac": l_jac,
                      "spec": l_spec, "occ": l_occ, "trip": l_trip}, \
            {"flowed_points": flowed}

    pred, aux = model(vertices, normals)
    l_sphere = sphere_constraint_loss(aux["flowed_points"])
    l_unif = sphere_uniformity_loss(aux["flowed_points"], max_samples=unif_max_samples,
                                    kernel=unif_kernel, t=unif_t)
    l_kin = aux["reg"]["kinetic"] if "reg" in aux else pred.new_zeros(())
    l_jac = aux["reg"]["jacobian"] if "reg" in aux else pred.new_zeros(())
    l_occ = occupancy_penalty(model, aux["flowed_points"][0]) if occ_weight else pred.new_zeros(())
    # spec-лосс и в JOINT (раньше считался только в warmup): заставляет карту делать
    # таргет-поле полосно-ограниченным на латент-гриде -> коллизии становятся безвредными
    # (в ячейку попадают точки с близким значением), что и есть источник пола ресэмплинга.
    # ВАЖНО: полевые лоссы берут ПОЛНЫЙ flowed (aux["flowed_points"] при grad_points>0 —
    # подвыборка, её индексы наружу не отдаются -> рассинхрон с target).
    flowed_f = aux.get("flowed_full", aux["flowed_points"])
    l_spec = (field_highpass_loss(model, flowed_f, target, spec_modes)
              if target is not None else pred.new_zeros(()))
    l_trip = (triplet_field_loss(flowed_f, target, triplet_anchors, triplet_k, triplet_margin)
              if (triplet_weight and target is not None) else pred.new_zeros(()))
    return pred, {"sphere": l_sphere, "unif": l_unif, "kinetic": l_kin, "jac": l_jac,
                  "spec": l_spec, "occ": l_occ, "trip": l_trip}, aux
