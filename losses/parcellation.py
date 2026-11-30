"""
Лоссы и метрики для кортикальной парцелляции (per-vertex классификация).

Модель выдаёт на каждую вершину логиты по ``K`` классам-зонам DKT
(``out_channels = K``); здесь — кросс-энтропия (таргет = целочисленная метка зоны)
и метрика **Dice**, усреднённая по реальным зонам. Фон / медиальная стена
(класс ``ignore_index``) не участвует ни в лоссе, ни в метрике — как в
парцелляционных бенчмарках (SPHARM-Net, spherical U-Net, GSNO).

Отдельный модуль, чтобы не смешивать с регрессионным :mod:`losses.data`
(rel_l2 для непрерывных полей вроде давления/миелина).

Соглашение о метках: таргет — целые ``0..K-1``, где ``0`` = фон (медиальная стена),
``1..K-1`` = зоны DKT. Перемап исходных VTK-меток в этот диапазон делает конвертер.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _flatten(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Привести к ``(M, K)`` логиты и ``(M,)`` long-метки.

    Допускает ``logits`` ``(B, N, K)`` и ``labels`` ``(B, N)`` или ``(B, N, 1)``.
    """
    if labels.dim() == logits.dim():          # (B, N, 1) -> (B, N)
        labels = labels.squeeze(-1)
    n_classes = logits.shape[-1]
    return logits.reshape(-1, n_classes), labels.reshape(-1).long()


def parcellation_ce_loss(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = 0
) -> torch.Tensor:
    """Кросс-энтропия по вершинам.

    Parameters
    ----------
    logits : torch.Tensor
        Логиты модели ``(B, N, K)`` (не софтмакс).
    labels : torch.Tensor
        Целочисленные метки зон ``(B, N)`` или ``(B, N, 1)``.
    ignore_index : int
        Класс, исключаемый из лосса (по умолчанию ``0`` — фон/медиальная стена).
    """
    lo, la = _flatten(logits, labels)
    return F.cross_entropy(lo, la, ignore_index=ignore_index)


@torch.no_grad()
def dice_score(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    ignore_index: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Средний Dice по реальным зонам (класс ``ignore_index`` исключён).

    ``Dice_c = 2 |P_c ∩ G_c| / (|P_c| + |G_c|)``; усреднение по зонам, реально
    присутствующим в ground truth данного образца.

    Returns
    -------
    mean_dice : torch.Tensor
        Скаляр — средний Dice по присутствующим зонам.
    per_class : torch.Tensor
        ``(num_classes,)`` — Dice по каждому классу (0 для отсутствующих).
    """
    lo, la = _flatten(logits, labels)
    pred = lo.argmax(dim=-1)
    per_class = lo.new_zeros(num_classes)
    present = torch.zeros(num_classes, dtype=torch.bool, device=lo.device)
    for c in range(num_classes):
        if c == ignore_index:
            continue
        g = la == c
        if not g.any():
            continue
        p = pred == c
        inter = (p & g).sum().to(lo.dtype)
        per_class[c] = 2.0 * inter / (p.sum().to(lo.dtype) + g.sum().to(lo.dtype) + eps)
        present[c] = True
    mean_dice = per_class[present].mean() if present.any() else lo.new_zeros(())
    return mean_dice, per_class
