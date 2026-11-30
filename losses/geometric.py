"""
Геометрические лоссы для CNF-части пайплайна (потока меш -> сфера).

* :func:`sphere_constraint_loss` — попадание точек потока на сферу: ``E[(||x|| - 1)^2]``.
* :func:`sphere_uniformity_loss` — равномерность распределения точек по сфере.
"""

from __future__ import annotations

import torch


def sphere_constraint_loss(points: torch.Tensor, radius: float = 1.0) -> torch.Tensor:
    """Лосс попадания на сферу: ``E[(||x|| - radius)^2]``.

    Заставляет поток приземлять точки на сферу радиуса ``radius`` (по умолчанию 1).

    Parameters
    ----------
    points : torch.Tensor
        Точки потока, форма ``(..., D)`` (например, ``(B, N, 3)``).
    radius : float
        Целевой радиус сферы.

    Returns
    -------
    torch.Tensor
        Скаляр.
    """
    norms = points.norm(dim=-1)
    return ((norms - radius) ** 2).mean()


def sphere_uniformity_loss(
    points: torch.Tensor,
    max_samples: int = 2048,
    kernel: str = "inverse",
    eps: float = 1e-3,
    t: float = 2.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Лосс равномерности распределения точек по сфере.

    Поощряет «расталкивание» точек, чтобы они равномерно покрывали S^2. Считается
    по парам точек; при больших ``N`` берётся случайная подвыборка ``max_samples``.

    Parameters
    ----------
    points : torch.Tensor
        Точки, форма ``(B, N, D)`` или ``(N, D)``.
    max_samples : int, optional
        Максимум точек на образец для попарных расстояний (контроль ``O(N^2)``).
        ``None`` — без подвыборки.
    kernel : {"inverse", "gaussian"}
        * ``"inverse"`` — отталкивающая энергия ``mean_{i!=j} 1 / (||s_i - s_j||^2 + eps)``.
        * ``"gaussian"`` — uniformity по Wang & Isola: ``log E_{i!=j} exp(-t ||s_i - s_j||^2)``.
    eps : float
        Сглаживание знаменателя для ``"inverse"``.
    t : float
        Масштаб ядра для ``"gaussian"``.
    normalize : bool
        Нормировать точки на единичную сферу перед расчётом (мерим угловое
        распределение). Это вычисление внутри лосса, не проекция в пайплайне.

    Returns
    -------
    torch.Tensor
        Скаляр.
    """
    if points.dim() == 2:
        points = points.unsqueeze(0)
    if points.dim() != 3:
        raise ValueError("points must be (B, N, D) or (N, D)")

    if normalize:
        points = points / points.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    batch_size, num_points, _ = points.shape
    if max_samples is not None and num_points > max_samples:
        idx = torch.randperm(num_points, device=points.device)[:max_samples]
        points = points[:, idx, :]
        num_points = max_samples

    if num_points < 2:
        return points.new_zeros(())

    # Попарные квадраты расстояний: (B, N, N). Считаем напрямую ||a-b||² = ||a||²+||b||²-2a·b,
    # БЕЗ torch.cdist: его sqrt даёт NaN-градиент при совпадающих точках (d||a-b||=(a-b)/||a-b||=0/0).
    g = points @ points.transpose(-1, -2)               # (B, N, N) = a·b
    sq = (points * points).sum(-1)                      # (B, N) = ||a||²
    sq_dist = (sq.unsqueeze(-1) + sq.unsqueeze(-2) - 2.0 * g).clamp_min(0.0)
    off_diag = ~torch.eye(num_points, dtype=torch.bool, device=points.device)
    num_pairs = num_points * (num_points - 1)

    if kernel == "inverse":
        vals = (1.0 / (sq_dist + eps)).masked_fill(~off_diag, 0.0)
        return vals.sum(dim=(1, 2)).div(num_pairs).mean()
    elif kernel == "gaussian":
        exp_vals = torch.exp(-t * sq_dist).masked_fill(~off_diag, 0.0)
        mean_exp = exp_vals.sum(dim=(1, 2)).div(num_pairs).clamp_min(1e-12)
        return mean_exp.log().mean()
    else:
        raise ValueError(f"kernel must be 'inverse' or 'gaussian', got {kernel!r}")
