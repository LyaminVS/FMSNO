"""Диагностика NaN/Inf: проверка тензоров/градиентов на каждой стадии.

Строго НАБЛЮДАТЕЛЬНАЯ: ничего не меняет в вычислениях (не клампит, не заменяет
NaN, не пропускает шаги). Только считает статистику (finite? сколько nan/inf,
max|.|, норма) и форматирует отчёт, чтобы увидеть, ГДЕ впервые рождается
не-finite — на какой стадии forward, в каком лоссе или уже в градиенте.

Идея: один шаг обучения порождает упорядоченную цепочку величин
    flowed -> grid -> fno -> pred -> loss_* -> grad_* -> param_*
Сканируем её по порядку и сообщаем ПЕРВУЮ не-finite. Ключевой различитель:
если forward и лоссы finite, а grad — нет, значит виноват backward (adjoint ОДУ
или norm()-сингулярность в sphere-лоссе), а не сам прямой проход.
"""
from __future__ import annotations

from typing import List, Optional

import torch


def tensor_row(name: str, t) -> dict:
    """Статистика одного тензора: finite, число nan/inf, max|.| (по конечным)."""
    if not torch.is_tensor(t):
        return {"name": name, "finite": True, "nan": 0, "inf": 0, "max": 0.0}
    n_nan = int(torch.isnan(t).sum())
    n_inf = int(torch.isinf(t).sum())
    fin = torch.isfinite(t)
    if t.numel() and bool(fin.any()):
        max_abs = float(t[fin].abs().max())
    else:
        max_abs = float("nan")
    return {"name": name, "finite": (n_nan == 0 and n_inf == 0),
            "nan": n_nan, "inf": n_inf, "max": max_abs}


def grad_row(name: str, module) -> dict:
    """Статистика градиентов модуля: finite, nan/inf, max|.|, L2-норма (по конечным)."""
    n_nan = n_inf = 0
    max_abs = 0.0
    sq = 0.0
    seen = False
    for p in module.parameters():
        g = p.grad
        if g is None:
            continue
        seen = True
        n_nan += int(torch.isnan(g).sum())
        n_inf += int(torch.isinf(g).sum())
        fin = torch.isfinite(g)
        if bool(fin.any()):
            gf = g[fin].abs()  # abs() корректно для комплексных градиентов FNO (спектр)
            max_abs = max(max_abs, float(gf.max()))
            # double: огромные (но конечные) градиенты переполняют float32 при pow(2).
            sq += float(gf.double().pow(2).sum())
    return {"name": name, "finite": (n_nan == 0 and n_inf == 0),
            "nan": n_nan, "inf": n_inf, "max": (max_abs if seen else float("nan")),
            "norm": (sq ** 0.5 if seen else float("nan"))}


def param_row(name: str, module) -> dict:
    """Статистика весов модуля (после step): обнаружить момент 'отравления'."""
    n_nan = n_inf = 0
    for p in module.parameters():
        n_nan += int(torch.isnan(p).sum())
        n_inf += int(torch.isinf(p).sum())
    return {"name": name, "finite": (n_nan == 0 and n_inf == 0),
            "nan": n_nan, "inf": n_inf, "max": float("nan")}


def first_bad(rows: List[dict]) -> Optional[str]:
    """Имя первой не-finite строки в порядке цепочки (или None)."""
    for r in rows:
        if not r["finite"]:
            return r["name"]
    return None


def fmt(rows: List[dict]) -> str:
    """Многострочный отчёт по цепочке: OK/BAD, max|.|, nan, inf (+норма для grad)."""
    out = []
    for r in rows:
        flag = "OK " if r["finite"] else "BAD"
        line = f"    {flag} {r['name']}: max|.|={r['max']:.3e} nan={r['nan']} inf={r['inf']}"
        if "norm" in r:
            line += f" norm={r['norm']:.3e}"
        out.append(line)
    return "\n".join(out)
