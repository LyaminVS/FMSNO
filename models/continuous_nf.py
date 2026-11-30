"""
Continuous Normalizing Flow (CNF): интегрирование ODE dx/dt = phi_theta(x, t)
от вершин меша (t=0) к образу-цели (t=1).

Интегрирование выполняется библиотекой ``torchdiffeq`` (Chen et al., Neural ODE /
FFJORD) — адаптивные/фиксированные солверы + adjoint-метод для O(1) памяти.

Модуль самодостаточен: только CNF-часть (velocity-поле + интегратор). NO-часть и
лоссы здесь намеренно отсутствуют.
"""

from __future__ import annotations

import contextlib
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from torchdiffeq import odeint, odeint_adjoint


class TimeDependentVelocityMLP(nn.Module):
    """MLP velocity-поле phi_theta(x, t) для dx/dt = phi(x, t), t in [0, 1]."""

    def __init__(
        self,
        spatial_dim: int = 3,
        hidden_dims: Tuple[int, ...] = (256, 256, 256),
        time_embedding_dim: int = 64,
        activation: Optional[nn.Module] = None,
        clip_radius: float = 3.0,
    ):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.time_embedding_dim = time_embedding_dim
        # Ограничение дрейфа: поле вычисляется на проекции точки в шар |x| <= clip_radius.
        # Внутри шара тождество (живые точки при |x|~1), снаружи |v| ограничен max по шару ->
        # за единицу времени точка сдвигается на конечную величину, вылет в inf/NaN невозможен.
        # 0 = выключено (прежнее поведение: SiLU-MLP линейно растёт вне данных).
        self.clip_radius = float(clip_radius)
        if activation is None:
            activation = nn.SiLU()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_embedding_dim),
            activation,
            nn.Linear(time_embedding_dim, time_embedding_dim),
            activation,
        )
        layers: List[nn.Module] = []
        in_f = spatial_dim + time_embedding_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_f, h), activation])
            in_f = h
        layers.append(nn.Linear(in_f, spatial_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, position: torch.Tensor, time_value: torch.Tensor) -> torch.Tensor:
        """position: (..., D), time_value: (...,) или скаляр — broadcast по строкам."""
        if time_value.dim() == 0:
            time_value = time_value.expand(position.shape[:-1])
        if self.clip_radius > 0:
            r = position.norm(dim=-1, keepdim=True)
            position = position * torch.clamp(self.clip_radius / r.clamp_min(1e-12), max=1.0)
        t_emb = self.time_mlp(time_value.unsqueeze(-1).float())
        x = torch.cat([position, t_emb], dim=-1)
        return self.net(x)


class _CNFODEFunc(nn.Module):
    """ODE-функция для torchdiffeq над augmented-состоянием (x, log_det).

    ``forward(t, state) -> d/dt state``. log_det интегрируется только если
    ``track_log_det=True`` (d/dt log|det J| = div_x phi).
    """

    def __init__(self, velocity_net: nn.Module, track_log_det: bool = False):
        super().__init__()
        self.velocity_net = velocity_net
        self.track_log_det = track_log_det

    def forward(
        self,
        t: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, _log_det = state

        if not self.track_log_det:
            dx = self.velocity_net(x, t)
            return dx, torch.zeros_like(_log_det)

        # Считаем div_x phi через autograd (точная трасса якобиана).
        with torch.enable_grad():
            x = x.requires_grad_(True)
            dx = self.velocity_net(x, t)
            divergence = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
            for coord in range(x.shape[-1]):
                grad_coord = torch.autograd.grad(
                    dx[..., coord].sum(), x, create_graph=True, retain_graph=True
                )[0]
                divergence = divergence + grad_coord[..., coord]
        return dx, divergence


class MeshCNF(nn.Module):
    """Интегрирует dx/dt = phi_theta(x, t) от t=0 (меш) к t=1 (цель) через torchdiffeq.

    Parameters
    ----------
    velocity_net : nn.Module, optional
        Поле phi_theta(x, t). По умолчанию :class:`TimeDependentVelocityMLP`.
    solver : str
        Метод torchdiffeq: фиксированные (``"euler"``, ``"rk4"``, ``"dopri5"`` и т.д.).
    rtol, atol : float
        Толерансы для адаптивных солверов.
    num_ode_steps : int, optional
        Число точек сетки для фиксированных солверов (через ``options={"step_size"}``).
    use_adjoint : bool
        Использовать ``odeint_adjoint`` (O(1) памяти по глубине интегрирования).
    accumulate_log_det : bool
        Накапливать ``log|det J|`` (нужно для замены переменных). Дорого: +autograd.
    """

    def __init__(
        self,
        velocity_net: Optional[nn.Module] = None,
        solver: str = "dopri5",
        rtol: float = 1e-5,
        atol: float = 1e-5,
        num_ode_steps: Optional[int] = None,
        use_adjoint: bool = True,
        accumulate_log_det: bool = False,
        reg_n_points: int = 4096,
    ):
        super().__init__()
        self.velocity_net = velocity_net or TimeDependentVelocityMLP()
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.num_ode_steps = num_ode_steps
        self.use_adjoint = use_adjoint
        self.accumulate_log_det = accumulate_log_det
        # Подвыборка точек для kinetic/Jacobian-регуляризации (см. _compute_reg);
        # жёсткость поля — глобальное свойство, случайной подвыборки достаточно.
        self.reg_n_points = reg_n_points
        self.ode_func = _CNFODEFunc(self.velocity_net, track_log_det=accumulate_log_det)

    def forward(
        self,
        mesh_vertices: torch.Tensor,
        return_intermediates: bool = False,
        reverse: bool = False,
        return_reg: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]],
        Tuple[torch.Tensor, torch.Tensor, dict],
    ]:
        """
        Parameters
        ----------
        mesh_vertices : (batch, num_points, D)
            Начальные позиции: X_mesh при ``reverse=False``, либо точки-цель
            (например, на сфере) при ``reverse=True``.
        return_intermediates : bool
            Если True — вернуть ещё и траекторию [x(t0), ..., x(t1)].
        reverse : bool
            Если True — интегрировать ODE назад, t: 1 -> 0 (обратный flow).
            То же поле phi, обратное направление времени.

        Returns
        -------
        flowed_points : (batch, num_points, D)
            x(1) (прямой) или x(0) (обратный) после интегрирования.
        log_abs_det_jacobian : (batch, num_points)
            Нули при ``accumulate_log_det=False`` (по умолчанию); иначе интеграл
            div phi вдоль траектории (со знаком, согласованным с направлением t).
        """
        if mesh_vertices.dim() != 3:
            raise ValueError("mesh_vertices must have shape (batch, num_points, D)")

        batch_size, num_points, _ = mesh_vertices.shape
        device = mesh_vertices.device
        dtype = mesh_vertices.dtype

        log_det0 = torch.zeros(batch_size, num_points, device=device, dtype=dtype)
        state0 = (mesh_vertices, log_det0)

        t_start, t_end = (1.0, 0.0) if reverse else (0.0, 1.0)
        if (return_intermediates or return_reg) and self.num_ode_steps:
            t_eval = torch.linspace(
                t_start, t_end, self.num_ode_steps + 1, device=device, dtype=dtype
            )
        else:
            t_eval = torch.tensor([t_start, t_end], device=device, dtype=dtype)

        options = None
        if self.num_ode_steps is not None and self.solver in {
            "euler",
            "midpoint",
            "rk4",
            "explicit_adams",
            "implicit_adams",
        }:
            options = {"step_size": 1.0 / float(self.num_ode_steps)}

        integrator = odeint_adjoint if self.use_adjoint else odeint
        # Direct backprop (без adjoint) держит весь граф ОДУ в VRAM -> OOM на больших N.
        # При offload_cpu выгружаем saved-активации в CPU-RAM (PCIe вместо recompute);
        # с adjoint не нужно (он сам O(1) по памяти).
        offload = getattr(self, "offload_cpu", False) and (not self.use_adjoint) and mesh_vertices.is_cuda
        # pin_memory=False: на шаренном сервере pinned-память упирается в ulimit memlock и
        # давит на общую RAM; pageable надёжнее, потеря скорости передачи невелика.
        cm = torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else contextlib.nullcontext()
        with cm:
            x_path, log_det_path = integrator(
                self.ode_func,
                state0,
                t_eval,
                method=self.solver,
                rtol=self.rtol,
                atol=self.atol,
                options=options,
            )

        flowed = x_path[-1]
        log_det = log_det_path[-1]

        if return_reg:
            return flowed, log_det, self._compute_reg(x_path, t_eval)
        if return_intermediates:
            trajectory = [x_path[i] for i in range(x_path.shape[0])]
            return flowed, log_det, trajectory
        return flowed, log_det

    def _compute_reg(self, x_path: torch.Tensor, t_eval: torch.Tensor) -> dict:
        """Kinetic + Jacobian-Frobenius (Hutchinson) регуляризация velocity-поля.

        Считается на ДЕТАЧНУТЫХ точках траектории — backprop через ОДУ намеренно
        не делаем (именно обратная ОДУ adjoint и расходится). При этом результат
        дифференцируем по параметрам velocity-сети, поэтому штрафует жёсткость поля
        ``phi(x, t)`` там, где реально проходит поток:

        * kinetic  = mean_t E_x ||phi(x, t)||^2           (медленный/прямой поток);
        * jacobian = mean_t E_x ||J_phi(x, t)||_F^2,
          где ||J||_F^2 оценивается по Хатчинсону: E_eps ||eps^T J||^2, eps~N(0,I),
          через один vector-Jacobian product на шаг.

        Снижение этих величин делает поле гладким -> обратная ОДУ adjoint перестаёт
        переполняться. Возвращает dict со скалярами ``kinetic`` / ``jacobian``.
        """
        n_steps = x_path.shape[0]
        kinetic = x_path.new_zeros(())
        jacobian = x_path.new_zeros(())
        for k in range(n_steps):
            xk = x_path[k].detach()                       # (B, N, D), без истории ОДУ
            n_pts = xk.shape[1]
            if self.reg_n_points and n_pts > self.reg_n_points:
                idx = torch.randperm(n_pts, device=xk.device)[: self.reg_n_points]
                xk = xk[:, idx, :]
            xk = xk.contiguous().requires_grad_(True)     # свежий лист для autograd
            tk = t_eval[k]
            with torch.enable_grad():
                fk = self.velocity_net(xk, tk)            # (B, N, D)
                kinetic = kinetic + fk.pow(2).sum(-1).mean()
                eps = torch.randn_like(xk)                # Хатчинсон-оценка ||J||_F^2
                vjp = torch.autograd.grad(
                    fk, xk, grad_outputs=eps, create_graph=True
                )[0]
                jacobian = jacobian + vjp.pow(2).sum(-1).mean()
        return {"kinetic": kinetic / n_steps, "jacobian": jacobian / n_steps}

    def inverse(
        self,
        points: torch.Tensor,
        return_intermediates: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]],
    ]:
        """Обратный flow: интегрирование того же поля назад, t: 1 -> 0.

        Удобная обёртка над ``forward(..., reverse=True)``. ``points`` — точки в
        t=1 (например, на сфере), возвращает их прообраз в t=0 (на меше).
        """
        return self.forward(
            points, return_intermediates=return_intermediates, reverse=True
        )
