"""
Пайплайн CNF -> (spherical) GINO -> inverse CNF.

Идея
----
1. **CNF** отображает вершины меша на сферу (нерегулярное облако точек на S^2).
   См. :class:`models.continuous_nf.MeshCNF`.
2. **GINO** (стоковый ``neuralop.models.GINO``) интегрирует входную функцию с этих
   нерегулярных точек на **регулярную сетку на сфере** (equirectangular lat-lon
   сетка 3D-точек как ``latent_queries``), прогоняет через нейрооператор в
   латентном пространстве и интегрирует обратно (output GNO) в те же точки на S^2.

   Оператор в середине **выбирается**:
   * ``operator="fno"``  — обычный 2D ``SpectralConv`` (стандартный GINO);
   * ``operator="sfno"`` — ``SphericalConv`` (сферические гармоники, как в SFNO),
     прокидывается в стоковый GINO через ``fno_conv_module`` без модификации
     библиотеки.
3. **Inverse CNF** переносит предсказанное поле (закреплённое на тех же точках на
   S^2) обратно на меш: обратный flow двигает только координаты, значения поля
   едут вместе с точками.

Лосс здесь намеренно не реализован.

.. note ::
    Батчинг — как в оригинальном GINO: геометрия (input/output queries) общая для
    всего батча; батчевое измерение несут только признаки ``features``.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralop.models import GINO
from neuralop.layers.spectral_convolution import SpectralConv
import neuralop.layers.neighbor_search as _nbr_search

from .continuous_nf import MeshCNF, TimeDependentVelocityMLP


def _chunked_neighbor_search(data, queries, radius, return_norm=False, _budget=40_000_000):
    """Замена native_neighbor_search из neuralop: дефолт материализует ПОЛНУЮ
    матрицу cdist(queries, data) (латент×поверхность) -> сотни ГБ при alpha=3.
    Тут cdist считается блоками queries (память O(chunk×n_data)); тот же CSR-выход.
    Поиск соседей недифференцируем -> под no_grad (иначе cdist держит результат
    для backward и снова OOM)."""
    eps = 1e-7
    with torch.no_grad():
        n_d = int(data.shape[0])
        chunk = max(1, int(_budget // max(n_d, 1)))
        dev = queries.device
        idx_parts, cnt_parts, w_parts = [], [], []
        for g0 in range(0, queries.shape[0], chunk):
            d = torch.cdist(queries[g0:g0 + chunk], data)
            d = torch.where(d == 0.0, torch.as_tensor(eps, device=d.device, dtype=d.dtype), d)
            d = torch.where(d <= radius, d, torch.zeros((), device=d.device, dtype=d.dtype))
            nz = d.nonzero()
            idx_parts.append(nz[:, 1])
            cnt_parts.append((d > 0).sum(dim=1))
            if return_norm:
                w_parts.append(d[nz[:, 0], nz[:, 1]])
        neighbors_index = (torch.cat(idx_parts) if idx_parts else torch.empty(0, device=dev)).long()
        counts = torch.cat(cnt_parts) if cnt_parts else torch.zeros(0, device=dev)
        splits = torch.cat([torch.zeros(1, device=dev), torch.cumsum(counts, 0)]).long()
        out = {"neighbors_index": neighbors_index, "neighbors_row_splits": splits}
        if return_norm:
            w = torch.cat(w_parts) if w_parts else torch.empty(0, device=dev)
            out["weights"] = w ** 2
        return out


# Подменяем модульную функцию ДО создания GINO/NeighborSearch (они привязывают
# self.search_fn = native_neighbor_search в __init__, читая этот глобал).
_nbr_search.native_neighbor_search = _chunked_neighbor_search


def _resolve_use_torch_scatter(flag: Optional[bool]) -> bool:
    """True/False как есть; None -> автоопределение по наличию torch_scatter."""
    if flag is not None:
        return flag
    import importlib.util

    return importlib.util.find_spec("torch_scatter") is not None


def build_equirectangular_unit_vectors(
    grid_height: int,
    grid_width: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Единичные векторы узлов регулярной lat-lon сетки, форма ``(H, W, 3)``.

    Широта (latitude) равномерна в ``(-pi/2, pi/2)``, долгота (longitude) — в
    ``[-pi, pi)``. Это согласуется с equiangular-сеткой, которую предполагает
    SHT внутри :class:`SphericalConv`.
    """
    # Узлы по центрам ячеек, чтобы не дублировать полюса/шов.
    lat = (torch.arange(grid_height, device=device, dtype=dtype) + 0.5) / grid_height
    lat = (0.5 - lat) * math.pi  # (pi/2 .. -pi/2)
    lon = (torch.arange(grid_width, device=device, dtype=dtype) + 0.5) / grid_width
    lon = (lon * 2.0 - 1.0) * math.pi  # (-pi .. pi)

    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
    gx = torch.cos(lat_grid) * torch.cos(lon_grid)
    gy = torch.cos(lat_grid) * torch.sin(lon_grid)
    gz = torch.sin(lat_grid)
    return torch.stack([gx, gy, gz], dim=-1)  # (H, W, 3)


def build_torus_grid(
    grid_height: int,
    grid_width: int,
    r: float = 0.5,
    R: float = 1.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Узлы регулярной сетки на торе (R=1, r=0.5 по умолчанию, как в OTNO), форма
    ``(H, W, 3)``. theta — малый круг (через r), phi — большой (через R); обе оси
    периодичны, что идеально для обычного 2D-FNO."""
    theta = torch.arange(grid_height, device=device, dtype=dtype) / grid_height * 2.0 * math.pi
    phi = torch.arange(grid_width, device=device, dtype=dtype) / grid_width * 2.0 * math.pi
    th, ph = torch.meshgrid(theta, phi, indexing="ij")
    x = (R + r * torch.cos(th)) * torch.cos(ph)
    y = (R + r * torch.cos(th)) * torch.sin(ph)
    z = r * torch.sin(th)
    return torch.stack([x, y, z], dim=-1)  # (H, W, 3)


class SphereGINOFlow(nn.Module):
    """CNF -> регулярная сфера через GINO -> inverse CNF.

    Вход GINO имеет ``3 + 3 + normal_channels`` каналов: физ. координаты ‖
    координаты после CNF ‖ нормаль (по умолчанию 9 каналов).

    Parameters
    ----------
    out_channels : int
        Размерность выходного поля (например, 1 для давления).
    normal_channels : int
        Сколько компонент нормали добавлять во вход GINO (3 -> 9 каналов всего,
        2 -> 8, 0 -> без нормали).
    operator : {"fno", "sfno"}
        Нейрооператор на регулярной сфере (см. модульный docstring).
    equirect_height, equirect_width : int
        Размер регулярной lat-lon сетки (латентная геометрия GINO на S^2).
    fno_n_modes : tuple[int, int]
        Число мод оператора по (lat, lon). Должно быть < H//2 и W//2.
    fno_hidden_channels, fno_n_layers : int
        Параметры латентного нейрооператора.
    in_gno_radius, out_gno_radius : float
        Радиусы поиска соседей в 3D для входного/выходного GNO (на единичной сфере).
    cnf : MeshCNF, optional
        Готовый CNF-модуль. По умолчанию создаётся новый.
    cnf_kwargs : dict, optional
        Аргументы для нового :class:`MeshCNF`, если ``cnf`` не передан.
    gino_kwargs : dict, optional
        Доп. аргументы, прокидываемые в стоковый :class:`GINO`.
    """

    def __init__(
        self,
        out_channels: int = 1,
        normal_channels: int = 3,
        operator: str = "fno",
        equirect_height: int = 64,
        equirect_width: int = 128,
        expand_factor: Optional[float] = None,
        latent_geometry: str = "sphere",
        fno_n_modes: Tuple[int, int] = (16, 16),
        fno_hidden_channels: int = 64,
        fno_n_layers: int = 4,
        lifting_channel_ratio: int = 2,
        projection_channel_ratio: int = 2,
        use_channel_mlp: bool = False,
        channel_mlp_expansion: Optional[float] = None,
        channel_mlp_dropout: float = 0,
        norm: Optional[str] = "group_norm",
        norm_groups: int = 1,
        factorization: Optional[str] = None,
        rank: float = 1,
        in_gno_radius: float = 0.15,
        out_gno_radius: float = 0.15,
        gno_use_torch_scatter: Optional[bool] = None,
        cnf: Optional[MeshCNF] = None,
        cnf_kwargs: Optional[dict] = None,
        gino_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        operator = operator.lower()
        if operator not in {"fno", "sfno"}:
            raise ValueError(f"operator must be 'fno' or 'sfno', got {operator!r}")
        if len(fno_n_modes) != 2:
            raise ValueError("fno_n_modes must be 2D (lat, lon) for a spherical grid")
        if normal_channels < 0:
            raise ValueError("normal_channels must be >= 0")
        self.operator = operator
        self.equirect_height = equirect_height
        self.equirect_width = equirect_width
        if latent_geometry not in {"sphere", "torus"}:
            raise ValueError("latent_geometry must be 'sphere' or 'torus'")
        self.latent_geometry = latent_geometry
        # expand_factor (alpha): None -> fixed equirect_height x width grid;
        # else per-sample n_sqrt = ceil(sqrt(alpha * N_surface)) -> n_sqrt^2 latent
        # points (same count as OTNO with alpha=3).
        self.expand_factor = expand_factor
        self.normal_channels = normal_channels

        # Вход GINO собирается внутри forward: физ. координаты (3) ||
        # координаты после CNF (3) || нормаль (normal_channels).
        in_channels = 3 + 3 + normal_channels
        self.in_channels = in_channels

        # 1) CNF: меш -> сфера (и обратно через .inverse).
        self.cnf = cnf or MeshCNF(
            velocity_net=TimeDependentVelocityMLP(), **(cnf_kwargs or {})
        )

        # 2) GINO на регулярной сфере. Выбор оператора = выбор conv-модуля.
        #    SFNO требует dense-факторизацию (как в neuralop.models.SFNO).
        if operator == "sfno":
            # Ленивый импорт: torch_harmonics нужен только для SFNO.
            from neuralop.layers.spherical_convolution import SphericalConv

            conv_module = SphericalConv
            factorization = "dense"
        else:
            conv_module = SpectralConv

        gino_defaults = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            # input GNO с transform_type="linear" умножает ядро на признаки,
            # поэтому выход ядра (fno_in_channels) должен совпасть с in_channels.
            fno_in_channels=in_channels,
            gno_coord_dim=3,  # точки на S^2 заданы 3D-координатами
            fno_n_modes=fno_n_modes,  # 2D оператор на (lat, lon)
            fno_hidden_channels=fno_hidden_channels,
            fno_n_layers=fno_n_layers,
            fno_lifting_channel_ratio=lifting_channel_ratio,
            projection_channel_ratio=projection_channel_ratio,
            fno_use_channel_mlp=use_channel_mlp,
            fno_channel_mlp_dropout=channel_mlp_dropout,
            fno_norm=norm,
            fno_norm_groups=norm_groups,
            fno_factorization=factorization,
            fno_rank=rank,
            fno_conv_module=conv_module,
            in_gno_radius=in_gno_radius,
            out_gno_radius=out_gno_radius,
            gno_use_open3d=False,  # координаты на сфере, не «настоящий» 3D-бокс
            # torch_scatter ускоряет групповую редукцию в GNO (векторно вместо
            # python-цикла). Если не указано — включаем при наличии пакета,
            # иначе тихий фолбэк на нативный PyTorch (без варнинга).
            gno_use_torch_scatter=_resolve_use_torch_scatter(gno_use_torch_scatter),
        )
        # channel_mlp_expansion релевантен только при use_channel_mlp=True.
        if channel_mlp_expansion is not None:
            gino_defaults["fno_channel_mlp_expansion"] = channel_mlp_expansion
        gino_defaults.update(gino_kwargs or {})
        self.gino = GINO(**gino_defaults)

        # Фиксированная латентная сетка как буфер (используется при expand_factor=None).
        grid = self._build_grid(equirect_height, equirect_width)
        self.register_buffer("latent_queries", grid.unsqueeze(0), persistent=False)

    def _build_grid(self, h: int, w: int, device=None, dtype=torch.float32) -> torch.Tensor:
        """(H, W, 3) узлы латентной сетки: сфера или тор (R=1, r=0.5)."""
        if self.latent_geometry == "torus":
            return build_torus_grid(h, w, device=device, dtype=dtype)
        return build_equirectangular_unit_vectors(h, w, device=device, dtype=dtype)

    def encode(self, mesh_vertices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """CNF-прямой flow: меш -> облако точек у сферы. Возвращает (flowed, log_det).

        Точки **не** проецируются жёстко на единичную сферу — «умный» перенос на
        регулярную сферическую сетку делает входной GNO своим integral transform.
        """
        return self.cnf(mesh_vertices)

    def forward(
        self,
        mesh_vertices: torch.Tensor,
        normals: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Вход GINO собирается из 3+3+``normal_channels`` каналов:
        физ. координаты ‖ координаты после CNF ‖ нормаль.

        Parameters
        ----------
        mesh_vertices : (B, N, 3)
            Вершины меша (физические координаты). Геометрия общая для батча.
        normals : (B, N, >=normal_channels), optional
            Нормали в физическом пространстве. Обязательны при
            ``normal_channels > 0`` (берутся первые ``normal_channels`` компонент).

        Returns
        -------
        pred_per_vertex : (B, N, out_channels)
            Предсказанное поле, отнесённое к исходным вершинам меша по индексному
            соответствию точек.
        aux : dict
            Промежуточные величины для будущих лоссов:
            ``flowed_points`` (B, N, 3), ``gino_input`` (B, N, in_channels),
            ``log_det_forward`` (B, N), ``mesh_reconstructed`` (B, N, 3),
            ``log_det_inverse`` (B, N), ``latent_queries`` (1, H, W, 3).
        """
        if mesh_vertices.dim() != 3 or mesh_vertices.shape[-1] != 3:
            raise ValueError("mesh_vertices must be (B, N, 3)")
        prof = getattr(self, "profile", False)

        def _now():
            if prof and torch.cuda.is_available():
                torch.cuda.synchronize()
            return time.perf_counter()

        # 1) CNF: меш -> облако точек у сферы (без жёсткой проекции).
        _t = _now()
        flowed, log_det_fwd = self.cnf(mesh_vertices)
        t_cnf = _now() - _t

        # Вход GINO: физ. координаты || координаты после CNF || нормаль.
        feature_parts = [mesh_vertices, flowed]
        if self.normal_channels > 0:
            if normals is None:
                raise ValueError(
                    f"normals required (normal_channels={self.normal_channels})"
                )
            feature_parts.append(normals[..., : self.normal_channels])
        x = torch.cat(feature_parts, dim=-1)  # (B, N, in_channels)

        # Геометрия общая для батча (ограничение GINO): берём первый образец.
        geom = flowed[:1]  # (1, N, 3)

        # 2) GINO: нерегулярные точки -> регулярная сетка -> оператор -> обратно.
        #    Перенос на/со сферической сетки полностью на стороне GNO.
        if self.expand_factor:
            n_pts = mesh_vertices.shape[1]
            n_sqrt = max(2, math.ceil(math.sqrt(self.expand_factor * n_pts)))
            latent_queries = self._build_grid(
                n_sqrt, n_sqrt, device=flowed.device, dtype=flowed.dtype
            ).unsqueeze(0)
        else:
            latent_queries = self.latent_queries.to(device=flowed.device, dtype=flowed.dtype)
        _t = _now()
        pred = self.gino(
            input_geom=geom,
            latent_queries=latent_queries,
            output_queries=geom,
            x=x,
        )  # (B, N, out_channels)
        t_gino = _now() - _t

        # 3) Inverse CNF: точный обратный flow (для возможных лоссов; поле к
        #    вершинам относится по индексу, обратный flow для этого не нужен).
        mesh_recon, log_det_inv = self.cnf.inverse(flowed)

        aux = {
            "flowed_points": flowed,
            "gino_input": x,
            "log_det_forward": log_det_fwd,
            "mesh_reconstructed": mesh_recon,
            "log_det_inverse": log_det_inv,
            "latent_queries": latent_queries,
        }
        if prof:
            aux["timings"] = {"cnf": t_cnf, "gino": t_gino, "n_sqrt": int(latent_queries.shape[1])}
        return pred, aux
