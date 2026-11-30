"""
Суррогатный лосс по данным AhmedML.

Модель-суррогат предсказывает per-vertex поле (например, давление ``pMean``).
:func:`surrogate_data_loss` сравнивает предсказание с ground truth.

Поддерживает:
* ``"rel_l2"`` — относительная L2-ошибка (стандарт для нейрооператоров);
* ``"mse"``    — среднеквадратичная ошибка;
* ``"mae"``    — средняя абсолютная ошибка.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _align_shapes(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Привести pred/target к одной форме ``(B, N, C)``.

    Допускает target формы ``(B, N)`` при ``pred`` ``(B, N, 1)`` и наоборот.
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(-1)
    if target.dim() == 2:
        target = target.unsqueeze(-1)
    if pred.shape != target.shape:
        raise ValueError(
            f"pred/target shape mismatch after alignment: {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    return pred, target


def relative_l2_loss(
    pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Относительная L2-ошибка, усреднённая по образцам батча.

    ``mean_b ||pred_b - target_b||_2 / ||target_b||_2``.
    """
    pred, target = _align_shapes(pred, target)
    diff = (pred - target).flatten(start_dim=1).norm(dim=1)
    denom = target.flatten(start_dim=1).norm(dim=1).clamp_min(eps)
    return (diff / denom).mean()


def surrogate_data_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    kind: str = "rel_l2",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Суррогатный лосс по данным: сравнение предсказанного поля с ground truth.

    Parameters
    ----------
    pred : torch.Tensor
        Предсказание модели, форма ``(B, N, C)`` или ``(B, N)``.
    target : torch.Tensor
        Истинное поле AhmedML (например, ``pMean``), та же форма.
    kind : {"rel_l2", "mse", "mae"}
        Тип ошибки.
    eps : float
        Сглаживание знаменателя для ``"rel_l2"``.

    Returns
    -------
    torch.Tensor
        Скаляр.
    """
    if kind == "rel_l2":
        return relative_l2_loss(pred, target, eps=eps)
    pred, target = _align_shapes(pred, target)
    if kind == "mse":
        return F.mse_loss(pred, target)
    elif kind == "mae":
        return F.l1_loss(pred, target)
    else:
        raise ValueError(f"kind must be 'rel_l2', 'mse' or 'mae', got {kind!r}")
