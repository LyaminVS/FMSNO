"""Триплет-лосс по значению поля: точки с БЛИЗКИМ давлением должны лежать рядом на сфере,
с далёким — далеко.

Мотивация. Пол ресэмплинга splat берётся не от числа коллизий, а от РАЗБРОСА значений поля
внутри ячейки грида (splat усредняет попавшие точки). Значит коллизии можно не устранять,
а сделать безвредными: пусть в одну ячейку попадают точки с почти равным полем. Прямые попытки
уменьшить ЧИСЛО коллизий (w_unif, occupancy) не сработали — они бьют не в ту величину.

Форма — именно триплет (порядок), а не «сохраняй расстояния»: изометрии поверхность→сфера не
существует (Гаусс), достижимо лишь сохранение порядка соседства.

Стоимость: только при обучении, на подвыборке M якорей -> O(M^2) при малом M (2048-4096);
инференс не затрагивается вообще.
"""
from __future__ import annotations

import torch


def triplet_field_loss(
    flowed: torch.Tensor,
    field: torch.Tensor,
    n_anchors: int = 2048,
    k_cand: int = 16,
    margin: float = 0.2,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Триплет по полю: d(y_i, y_pos) + margin < d(y_i, y_neg).

    Parameters
    ----------
    flowed : (B, N, D)
        Позиции точек после CNF (на сфере). Градиент течёт сюда.
    field : (B, N) | (B, N, 1)
        Целевое поле (у нас — пер-сэмпл стандартизованное давление). Константа, без градиента.
    n_anchors : int
        Размер подвыборки M (якоря). O(M^2) память/время.
    k_cand : int
        Из скольких ближайших/дальних по |Δp| кандидатов случайно берём positive/negative.
    margin : float
        Зазор в единицах хордового расстояния на единичной сфере (диапазон [0, 2]).

    Returns
    -------
    Скаляр — среднее по батчу значение triplet-margin лосса.
    """
    if flowed.dim() != 3:
        raise ValueError("flowed must be (B, N, D)")
    f = field if field.dim() == 2 else field.reshape(field.shape[0], field.shape[1])
    B, N = flowed.shape[0], flowed.shape[1]
    M = int(min(n_anchors, N))
    if M < 4:                                   # слишком мало точек — лосс не определён
        return flowed.new_zeros(())
    K = int(max(1, min(k_cand, M - 2)))

    losses = []
    for b in range(B):
        idx = torch.randperm(N, device=flowed.device, generator=generator)[:M]
        y = flowed[b][idx]                       # (M, D) — с градиентом
        p = f[b][idx].detach().reshape(-1, 1)    # (M, 1) — поле, без градиента

        dp = (p - p.t()).abs()                   # (M, M) разница значений поля
        # positive: из K ближайших по |Δp| (столбец 0 = сам объект, dp=0 -> отбрасываем)
        _, i_near = torch.topk(dp, k=K + 1, dim=1, largest=False)
        i_near = i_near[:, 1:]                                        # (M, K)
        # negative: из K самых далёких по |Δp|
        _, i_far = torch.topk(dp, k=K, dim=1, largest=True)           # (M, K)

        r1 = torch.randint(0, K, (M,), device=flowed.device, generator=generator)
        r2 = torch.randint(0, K, (M,), device=flowed.device, generator=generator)
        j = i_near.gather(1, r1[:, None]).squeeze(1)
        k = i_far.gather(1, r2[:, None]).squeeze(1)

        d_pos = torch.linalg.norm(y - y[j], dim=1)   # хордовое расстояние (монотонно геодезич.)
        d_neg = torch.linalg.norm(y - y[k], dim=1)
        losses.append(torch.relu(d_pos - d_neg + margin).mean())
    return torch.stack(losses).mean()
