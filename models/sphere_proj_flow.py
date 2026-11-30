"""CNF + фиксированная сферическая/торическая проекция + FNO (без GNO).

Замена GINO: вместо обучаемого GNO-переноса нерегулярное<->регулярное используется
ДЕТЕРМИНИРОВАННЫЙ билинейный splat/gather на регулярный латентный грид H×W.
Память O(N + H·W) — никакого поиска соседей, рёбер и MLP-по-рёбрам.

Пайплайн: CNF (меш->к сфере) -> splat(точки->грид) -> FNO(грид) -> gather(грид->точки).
По духу это OTNO-назначение точка<->ячейка, но аналитическое (ближайшие 4 ячейки с
билинейными весами), а не через OT.
"""
from __future__ import annotations

import inspect
import math
import time
from typing import Optional, Tuple

import torch
from torch import nn

from neuralop.models import FNO

from .continuous_nf import MeshCNF, TimeDependentVelocityMLP


class SphereProjFlow(nn.Module):
    """CNF + фиксированный билинейный проектор на грид + FNO.

    Вход forward: mesh_vertices (B, N, 3), normals (B, N, 3).
    Выход: pred (B, N, out_channels), aux с "flowed_points" (нужно сфер-лоссам).
    """

    def __init__(
        self,
        out_channels: int = 1,
        normal_channels: int = 3,
        equirect_height: int = 64,
        equirect_width: int = 128,
        expand_factor: Optional[float] = None,
        latent_geometry: str = "sphere",
        operator: str = "fno",
        sphere_grid: str = "equiangular",
        fno_n_modes: Tuple[int, int] = (16, 16),
        fno_hidden_channels: int = 64,
        fno_n_layers: int = 4,
        lifting_channels: int = 256,
        projection_channels: int = 256,
        use_channel_mlp: bool = False,
        channel_mlp_expansion: Optional[float] = None,
        channel_mlp_dropout: float = 0,
        norm: Optional[str] = "group_norm",
        norm_groups: int = 1,
        factorization: Optional[str] = None,
        rank: float = 1,
        domain_padding: Optional[float] = None,
        cd_head: bool = False,
        flow_dir: Tuple[float, float, float] = (1.0, 0.0, 0.0),
        cd_cross_normal: bool = False,
        cnf: Optional[nn.Module] = None,
        cnf_kwargs: Optional[dict] = None,
        fno_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        if latent_geometry not in {"sphere", "torus", "circle"}:
            raise ValueError("latent_geometry must be 'sphere', 'torus' or 'circle'")
        # circle = 1D латент (окружность) для 2D-входа (контур); sphere/torus = 2D латент для 3D.
        self.coord_dim = 2 if latent_geometry == "circle" else 3
        if latent_geometry == "circle" and operator != "fno":
            raise ValueError("latent_geometry='circle' supports operator='fno' only (SFNO — сферический)")
        if normal_channels < 0:
            raise ValueError("normal_channels must be >= 0")
        if sphere_grid not in {"equiangular", "legendre-gauss", "lobatto"}:
            raise ValueError("sphere_grid must be 'equiangular', 'legendre-gauss' or 'lobatto'")
        self.normal_channels = normal_channels
        self.latent_geometry = latent_geometry
        self.sphere_grid = sphere_grid
        self._znode_cache: dict = {}   # (H) -> z-узлы широтных рядов (для не-equiangular сеток)
        self.equirect_height = equirect_height
        self.equirect_width = equirect_width
        self.expand_factor = expand_factor
        self.cd_head = cd_head
        self.cd_cross_normal = cd_cross_normal
        self.register_buffer("flow_dir", torch.tensor(flow_dir, dtype=torch.float32))

        # Фичи точки: физ. координаты (D) || координаты после CNF (D) || нормаль.
        in_channels = self.coord_dim * 2 + normal_channels
        self.in_channels = in_channels

        # CNF: меш -> облако точек у сферы/окружности (velocity spatial_dim = coord_dim).
        self.cnf = cnf or MeshCNF(
            velocity_net=TimeDependentVelocityMLP(spatial_dim=self.coord_dim), **(cnf_kwargs or {}))

        # FNO напрямую на гриде (in_channels -> out_channels), без GINO.
        # circle -> 1D FNO (n_modes длины 1); sphere/torus -> 2D.
        n_modes_use = (int(fno_n_modes[0]),) if latent_geometry == "circle" else tuple(fno_n_modes)
        fno_args = dict(
            n_modes=n_modes_use,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=fno_hidden_channels,
            n_layers=fno_n_layers,
            lifting_channel_ratio=lifting_channels / fno_hidden_channels,
            projection_channel_ratio=projection_channels / fno_hidden_channels,
            use_channel_mlp=use_channel_mlp,
            channel_mlp_dropout=channel_mlp_dropout,
            norm=norm,
            norm_groups=norm_groups,
            factorization=factorization,
            rank=rank,
            domain_padding=domain_padding,
        )
        if channel_mlp_expansion is not None:
            fno_args["channel_mlp_expansion"] = channel_mlp_expansion
        fno_args.update(fno_kwargs or {})
        if operator == "sfno":
            # SFNO = FNO со SphericalConv (SHT/сфер-гармоники вместо 2D-FFT) — родной оператор
            # для сфер-латента (как у OTNO для сфер-варианта). partialclass фиксирует
            # factorization="dense" и conv_module -> НЕ передаём их повторно; domain_padding
            # ломает SHT на замкнутой сфере -> выключаем.
            from neuralop.models import SFNO as _OpCls
            fno_args.pop("factorization", None)
            fno_args.pop("rank", None)
            fno_args["domain_padding"] = None
        elif operator == "fno":
            _OpCls = FNO
        else:
            raise ValueError("operator must be 'fno' or 'sfno'")
        self.operator = operator
        allowed = set(inspect.signature(FNO.__init__).parameters)
        self.fno = _OpCls(**{k: v for k, v in fno_args.items() if k in allowed})
        # SHT-сетка НЕ прокидывается через конструктор SFNO (FNOBlocks зовёт SphericalConv
        # с фикс. kwargs), поэтому ставим её на conv-слои постфактум — тогда ряды splat
        # (на GL/Lobatto-узлах) и внутренняя SHT-квадратура согласованы.
        if operator == "sfno" and sphere_grid != "equiangular":
            for _conv in self.fno.fno_blocks.convs:
                _conv.sht_grids = [sphere_grid, sphere_grid]

    def _coords(self, p: torch.Tensor, H: int, W: int):
        """Точка (N,3) -> дробные координаты грида (v строки, u столбцы) + флаги
        зацикливания осей. sphere: широту клампим, долготу заворачиваем; torus: обе."""
        eps = 1e-9
        if self.latent_geometry == "torus":
            rho = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2).clamp_min(eps)
            theta = torch.atan2(p[:, 2], rho - 1.0)        # малый круг (R=1)
            phi = torch.atan2(p[:, 1], p[:, 0])            # большой круг
            v = (theta % (2 * math.pi)) / (2 * math.pi) * H
            u = (phi % (2 * math.pi)) / (2 * math.pi) * W
            return v, u, True, True
        d = p / p.norm(dim=1, keepdim=True).clamp_min(eps)
        lon = torch.atan2(d[:, 1], d[:, 0])
        u = ((lon / math.pi + 1.0) * 0.5) * W - 0.5   # долгота всегда равномерна
        if self.sphere_grid == "equiangular":
            lat = torch.arcsin(d[:, 2].clamp(-1.0, 1.0))
            v = (0.5 - lat / math.pi) * H - 0.5        # ряд линеен по широте
        else:
            v = self._z_to_row(d[:, 2].clamp(-1.0, 1.0), H)  # ряд по GL/Lobatto-узлам
        return v, u, False, True

    def _lat_z_nodes(self, H: int, device, dtype) -> torch.Tensor:
        """z-координаты (cos θ) широтных рядов текущей сетки, длиной H, по УБЫВАНИЮ
        (row 0 ~ северный полюс z≈+1). Совпадает с колатитудами SHT: tq=flip(arccos(cost))."""
        key = (H, self.sphere_grid, str(device))
        zt = self._znode_cache.get(key)
        if zt is None:
            from torch_harmonics.quadrature import legendre_gauss_weights, lobatto_weights
            if self.sphere_grid == "legendre-gauss":
                cost, _ = legendre_gauss_weights(H, -1.0, 1.0)
            else:  # lobatto
                cost, _ = lobatto_weights(H, -1.0, 1.0)
            cost = torch.as_tensor(cost, device=device, dtype=dtype)  # torch_harmonics может вернуть numpy
            tq = torch.flip(torch.arccos(cost.clamp(-1.0, 1.0)), dims=(0,))  # колатитуда 0->π
            zt = torch.cos(tq).contiguous()                                 # z: +1 -> -1 (убыв.)
            self._znode_cache[key] = zt
        return zt

    def _z_to_row(self, z: torch.Tensor, H: int) -> torch.Tensor:
        """Дробный индекс ряда для z=cos θ по неравномерным узлам (лин. интерполяция).
        Дифференцируем по z (индексы фикс. локально, дробь линейна) -> градиент к CNF."""
        zt = self._lat_z_nodes(H, z.device, z.dtype)        # (H,) убыв.
        i = torch.searchsorted(-zt, -z).clamp(1, H - 1)     # правый узел бракета
        z_hi = zt[i - 1]                                    # больший z (ряд i-1)
        z_lo = zt[i]                                        # меньший z (ряд i)
        w = (z_hi - z) / (z_hi - z_lo).clamp_min(1e-9)      # дробь в [0,1] внутри бракета
        return (i - 1).to(z.dtype) + w

    @staticmethod
    def _corners(v, u, H, W, wrap_row, wrap_col):
        i0 = torch.floor(v).long(); wi = v - i0
        j0 = torch.floor(u).long(); wj = u - j0
        for di, fi in ((0, 1.0 - wi), (1, wi)):
            ii = i0 + di
            ii = ii % H if wrap_row else ii.clamp(0, H - 1)
            for dj, fj in ((0, 1.0 - wj), (1, wj)):
                jj = j0 + dj
                jj = jj % W if wrap_col else jj.clamp(0, W - 1)
                yield ii * W + jj, fi * fj            # плоский индекс ячейки, вес

    def _neighbors(self, v, u, H, W, wrap_row, wrap_col):
        """Итератор (плоский индекс ячейки, вес) для splat/gather.
        splat_kernel='bilinear' -> 4 угла (partition of unity); 'gauss' -> окрестность
        радиуса R=ceil(3σ) с гауссовыми весами exp(-d²/2σ²) (d в ячейках). Гаусс острее
        при малом σ (сохраняет high-freq) и заполняет пустые ячейки хвостами -> покрытие."""
        if getattr(self, "splat_kernel", "bilinear") == "gauss":
            sigma = getattr(self, "splat_sigma", 0.3)
            R = max(1, int(math.ceil(3.0 * sigma)))
            inv = 1.0 / (2.0 * sigma * sigma)
            i0 = torch.floor(v).long(); j0 = torch.floor(u).long()
            for di in range(-R, R + 1):
                ii = i0 + di
                ii = ii % H if wrap_row else ii.clamp(0, H - 1)
                dv = v - (i0 + di).to(v.dtype)
                for dj in range(-R, R + 1):
                    jj = j0 + dj
                    jj = jj % W if wrap_col else jj.clamp(0, W - 1)
                    du = u - (j0 + dj).to(u.dtype)
                    yield ii * W + jj, torch.exp(-(dv * dv + du * du) * inv)
        else:
            yield from self._corners(v, u, H, W, wrap_row, wrap_col)

    def _splat(self, x, v, u, H, W, wr, wc) -> torch.Tensor:
        """Разбросать фичи точек по гриду (scatter-mean, ядро _neighbors) -> (C, H, W)."""
        C = x.shape[1]
        gf = x.new_zeros(C, H * W)
        gw = x.new_zeros(H * W)
        for flat, w in self._neighbors(v, u, H, W, wr, wc):
            gf.index_add_(1, flat, (x * w[:, None]).t())
            gw.index_add_(0, flat, w)
        return (gf / gw.clamp_min(1e-6)).view(C, H, W)

    def _gather(self, grid_out, v, u, H, W, wr, wc) -> torch.Tensor:
        """Собрать значения грида в точки (нормировка на сумму весов) -> (N, C_out).
        Для bilinear Σw=1 (тождество); для gauss Σw≠1, нормировка обязательна."""
        Cout = grid_out.shape[0]
        g = grid_out.reshape(Cout, H * W)
        out = v.new_zeros(v.shape[0], Cout)
        wsum = v.new_zeros(v.shape[0])
        for flat, w in self._neighbors(v, u, H, W, wr, wc):
            out = out + w[:, None] * g[:, flat].t()
            wsum = wsum + w
        return out / wsum.clamp_min(1e-9)[:, None]

    # ---- 1D circle-латент (coord_dim=2): точка на окружность -> 1D-грид W ----
    def _coords_circle(self, p: torch.Tensor, W: int) -> torch.Tensor:
        """2D-точка (N,2) -> дробный индекс 1D-грида окружности u в [0,W) (периодич.)."""
        eps = 1e-9
        d = p / p.norm(dim=1, keepdim=True).clamp_min(eps)
        theta = torch.atan2(d[:, 1], d[:, 0])                 # [-π,π]
        return (theta % (2 * math.pi)) / (2 * math.pi) * W

    def _neighbors1d(self, u: torch.Tensor, W: int):
        """(индекс ячейки, вес) на окружности: bilinear=2 соседа (partition of unity);
        gauss=окрестность R=ceil(3σ). Все индексы по модулю W (периодично)."""
        if getattr(self, "splat_kernel", "bilinear") == "gauss":
            sigma = getattr(self, "splat_sigma", 0.3)
            R = max(1, int(math.ceil(3.0 * sigma)))
            inv = 1.0 / (2.0 * sigma * sigma)
            j0 = torch.floor(u).long()
            for dj in range(-R, R + 1):
                jj = (j0 + dj) % W
                du = u - (j0 + dj).to(u.dtype)
                yield jj, torch.exp(-(du * du) * inv)
        else:
            j0 = torch.floor(u).long(); wj = u - j0
            for dj, fj in ((0, 1.0 - wj), (1, wj)):
                yield (j0 + dj) % W, fj

    def _splat1d(self, x: torch.Tensor, u: torch.Tensor, W: int) -> torch.Tensor:
        """Фичи точек -> 1D-грид окружности (scatter-mean) -> (C, W)."""
        C = x.shape[1]
        gf = x.new_zeros(C, W)
        gw = x.new_zeros(W)
        for flat, w in self._neighbors1d(u, W):
            gf.index_add_(1, flat, (x * w[:, None]).t())
            gw.index_add_(0, flat, w)
        return gf / gw.clamp_min(1e-6)

    def _gather1d(self, grid_out: torch.Tensor, u: torch.Tensor, W: int) -> torch.Tensor:
        """1D-грид -> точки (нормировка на сумму весов) -> (N, C_out)."""
        Cout = grid_out.shape[0]
        out = u.new_zeros(u.shape[0], Cout)
        wsum = u.new_zeros(u.shape[0])
        for flat, w in self._neighbors1d(u, W):
            out = out + w[:, None] * grid_out[:, flat].t()
            wsum = wsum + w
        return out / wsum.clamp_min(1e-9)[:, None]

    def _grid_sphere_normals(self, H, W, device, dtype) -> torch.Tensor:
        """Сферическая нормаль (=позиция) центра каждой ячейки равноугольного грида —
        обратное к _coords: lat=pi*(0.5-(i+0.5)/H), lon=pi*(2(j+0.5)/W-1). (3,H,W)."""
        i = torch.arange(H, device=device, dtype=dtype)
        j = torch.arange(W, device=device, dtype=dtype)
        lat = math.pi * (0.5 - (i + 0.5) / H)
        lon = math.pi * (2.0 * (j + 0.5) / W - 1.0)
        clat, slat = torch.cos(lat), torch.sin(lat)
        clon, slon = torch.cos(lon), torch.sin(lon)
        nx = clat[:, None] * clon[None, :]
        ny = clat[:, None] * slon[None, :]
        nz = slat[:, None].expand(H, W)
        return torch.stack([nx, ny, nz], dim=0)

    def forward(self, mesh_vertices: torch.Tensor, normals: Optional[torch.Tensor] = None):
        if mesh_vertices.dim() != 3 or mesh_vertices.shape[-1] != self.coord_dim:
            raise ValueError(f"mesh_vertices must be (B, N, {self.coord_dim})")
        prof = getattr(self, "profile", False)
        diag = getattr(self, "diag", False)
        diag_rows = [] if diag else None

        def now():
            if prof and torch.cuda.is_available():
                torch.cuda.synchronize()
            return time.perf_counter()

        reg_on = getattr(self, "regularize", False)
        grad_pts = getattr(self, "grad_points", 0)
        N_full = mesh_vertices.shape[1]
        # Память direct backprop ∝ N. Если 0<grad_points<N: forward CNF для ВСЕХ точек
        # без графа (полный грид для FNO), а граф/градиент храним только для M случайных
        # точек -> память CNF ∝ M; FNO учится на полном гриде, CNF — стохастич. градиент.
        subsample = (self.training and 0 < grad_pts < N_full and not getattr(self.cnf, "use_adjoint", False))
        t = now()
        if subsample:
            with torch.no_grad():
                flowed_all, log_det_fwd = self.cnf(mesh_vertices)
            idx = torch.randperm(N_full, device=mesh_vertices.device)[:grad_pts]
            if reg_on:
                flowed_g, _ld_g, reg = self.cnf(mesh_vertices[:, idx, :], return_reg=True)
            else:
                flowed_g, _ld_g = self.cnf(mesh_vertices[:, idx, :])
            flowed = flowed_all.clone()
            flowed[:, idx, :] = flowed_g                         # grad течёт только через M
            flowed_for_geo = flowed_g                            # геом-лоссы на подвыборке
        elif reg_on:
            # CNF возвращает ещё kinetic/Jacobian-регуляризацию поля (FFJORD-стиль).
            flowed, log_det_fwd, reg = self.cnf(mesh_vertices, return_reg=True)
            flowed_for_geo = flowed
        else:
            flowed, log_det_fwd = self.cnf(mesh_vertices)        # (B, N, 3)
            flowed_for_geo = flowed
        t_cnf = now() - t
        if diag:
            from utils import diag as _diag
            diag_rows.append(_diag.tensor_row("flowed", flowed))
            diag_rows.append(_diag.tensor_row("log_det", log_det_fwd))
            # ЯВНАЯ per-stage nan-диагностика (обходит diag_rows): печатает по порядку.
            with torch.no_grad():
                _fn = flowed[0].norm(dim=-1)
                _nn = int((~torch.isfinite(_fn)).sum())
                _fin = _fn[torch.isfinite(_fn)]
                print(f"[STAGE] CNF: flowed nan={_nn}/{flowed.shape[1]} "
                      f"maxnorm={(_fin.max().item() if _fin.numel() else float('nan')):.3e}", flush=True)
                if _nn > 0:
                    _bad = ~torch.isfinite(flowed[0]).all(-1)
                    _xin = mesh_vertices[0][_bad]
                    print(f"[STAGE]   nan-точки flowed: вход |x|=[{_xin.norm(dim=-1).min().item():.3f},"
                          f"{_xin.norm(dim=-1).max().item():.3f}] z=[{_xin[:,2].min().item():.3f},"
                          f"{_xin[:,2].max().item():.3f}] (из {N_full} точек)", flush=True)
        B, N, _ = mesh_vertices.shape

        feats = [mesh_vertices, flowed]
        if self.normal_channels > 0:
            if normals is None:
                raise ValueError(f"normals required (normal_channels={self.normal_channels})")
            feats.append(normals[..., : self.normal_channels])
        x = torch.cat(feats, dim=-1)                            # (B, N, in_channels)

        circle = (self.latent_geometry == "circle")
        if self.expand_factor:
            if circle:
                H, W = 1, max(2, math.ceil(self.expand_factor * N))     # 1D-грид окружности
            else:
                n_sqrt = max(2, math.ceil(math.sqrt(self.expand_factor * N)))
                H = W = n_sqrt
        else:
            H, W = self.equirect_height, self.equirect_width

        t_splat = t_fno = t_gather = 0.0
        outs = []
        for b in range(B):
            if circle:
                a = now()
                u1 = self._coords_circle(flowed[b], W)
                grid = self._splat1d(x[b], u1, W); t_splat += now() - a          # (C, W)
                a = now(); grid_out = self.fno(grid.unsqueeze(0)).squeeze(0); t_fno += now() - a  # (Cout, W)
                a = now(); g = self._gather1d(grid_out, u1, W); t_gather += now() - a
                outs.append(g)
                continue
            v, u, wr, wc = self._coords(flowed[b], H, W)
            a = now(); grid = self._splat(x[b], v, u, H, W, wr, wc); t_splat += now() - a
            if self.cd_head:
                # OTNO-совместимо: нормальный признак = cross(splat(n_surf), n_sphere_grid) —
                # кросс ПОСЛЕ сплата, со сферической нормалью ЯЧЕЙКИ грида (аналог cross(n_surf, n_torus)).
                if self.cd_cross_normal and self.normal_channels == 3:
                    off = 6                                                # normals идут после verts(3)+flowed(3)
                    Sg = self._grid_sphere_normals(H, W, grid.device, grid.dtype)
                    normg = torch.cross(grid[off:off + 3], Sg, dim=0)
                    grid = torch.cat([grid[:off], normg, grid[off + 3:]], dim=0)
                # Cd-голова: домножить вход FNO на splat весов n.flow_dir, потом mean.
                w = (normals[b][:, :3] @ self.flow_dir).unsqueeze(-1)      # (N,1)
                grid = grid * self._splat(w, v, u, H, W, wr, wc)          # (C,H,W)*(1,H,W)
            a = now(); grid_out = self.fno(grid.unsqueeze(0)).squeeze(0); t_fno += now() - a
            a = now(); g = self._gather(grid_out, v, u, H, W, wr, wc); t_gather += now() - a
            outs.append(g.mean().reshape(1) if self.cd_head else g)
            if diag and b == 0:
                from utils import diag as _diag
                diag_rows.append(_diag.tensor_row("coords_vu", torch.stack([v, u])))
                diag_rows.append(_diag.tensor_row("grid_in", grid))
                diag_rows.append(_diag.tensor_row("grid_out_fno", grid_out))
                with torch.no_grad():
                    _vmax = float(v.abs().max()); _umax = float(u.abs().max())
                    print(f"[STAGE] coords: v=[{float(v.min()):.1f},{float(v.max()):.1f}] "
                          f"u=[{float(u.min()):.1f},{float(u.max()):.1f}] (грид {H})", flush=True)
                    for _nm, _t in (("grid_in", grid), ("grid_out", grid_out), ("pred", g)):
                        _fin = _t[torch.isfinite(_t)]
                        print(f"[STAGE] {_nm}: nan={int((~torch.isfinite(_t)).sum())} "
                              f"max={(_fin.abs().max().item() if _fin.numel() else float('nan')):.3e}", flush=True)
        pred = torch.stack(outs, dim=0)                         # (B, N, Cout)

        # flowed_full — ВСЕ точки (grad течёт через подвыборку grad_points): нужен полевым
        # лоссам (spec/triplet), которым требуется соответствие точка<->значение поля.
        aux = {"flowed_points": flowed_for_geo, "flowed_full": flowed,
               "log_det_forward": log_det_fwd}
        if reg_on:
            aux["reg"] = reg
        if prof:
            aux["timings"] = {"cnf": t_cnf, "splat": t_splat, "fno": t_fno, "gather": t_gather, "H": H}
        if diag:
            from utils import diag as _diag
            diag_rows.append(_diag.tensor_row("pred", pred))
            # Минимальная норма точек потока: ~0 -> sphere_constraint_loss (norm() без
            # clamp) даёт NaN в backward даже при конечном forward.
            with torch.no_grad():
                fn = flowed.norm(dim=-1)
                aux["flowed_min_norm"] = float(fn.min())
                aux["flowed_max_norm"] = float(fn.max())
                # Полюсная диагностика: широта точек на сфере. Гипотеза SFNO-срыва — точки
                # скучиваются у полюсов (сингулярность equirect-грида/SHT) ПЕРЕД взрывом нормы.
                d = flowed / fn.clamp_min(1e-9).unsqueeze(-1)
                lat = torch.arcsin(d[..., 2].clamp(-1.0, 1.0))            # рад
                aux["flowed_pole_frac"] = float((lat.abs() > (80.0 * math.pi / 180.0)).float().mean())
                aux["flowed_lat_absmax_deg"] = float(lat.abs().max() * 180.0 / math.pi)
            aux["diag_rows"] = diag_rows
        return pred, aux
