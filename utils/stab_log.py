"""Лог устойчивости CNF под флагом --stab-log. Строго наблюдательный: веса и шаги не меняет.

Пишет stab_log.jsonl: пер-шаг (grad-норма CNF до clip, |flowed|, nan-guard) и периодические
пробы поля скоростей на фиксированном входе (|v|, оценка ||J||_F по Хатчинсону, dt*||J||_F как
прокси устойчивости явного rk4). На первом отброшенном шаге сохраняет состояние CNF до/после
и сам батч, чтобы момент взрыва воспроизводился офлайн.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch


def grad_norm(params) -> float:
    gs = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    if not gs:
        return 0.0
    return float(torch.norm(torch.stack(gs)))


def param_stats(module) -> dict:
    ps = [p.detach().float() for p in module.parameters()]
    return {"param_norm": float(torch.norm(torch.stack([p.norm() for p in ps]))),
            "param_absmax": max(float(p.abs().max()) for p in ps)}


def probe_flow(cnf, x_full: torch.Tensor, gen: torch.Generator, n_jac: int = 512) -> dict:
    vel = cnf.velocity_net
    steps = int(cnf.num_ode_steps or 8)
    dt = 1.0 / steps
    x = x_full.detach().float().clone()
    r = {"vmax": 0.0, "xmax": float(x.norm(dim=-1).max()), "nonfinite": 0.0,
         "jfro_mean": 0.0, "jfro_p99": 0.0, "jfro_max": 0.0}
    for k in range(steps):
        t0 = torch.tensor(k * dt, device=x.device)
        xs = x[:, :n_jac, :].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            y = vel(xs, t0)
            eps = torch.randn(y.shape, generator=gen, device=y.device, dtype=y.dtype)
            (g,) = torch.autograd.grad((y * eps).sum(), xs)
        jf = g.norm(dim=-1).flatten()
        jf = jf[torch.isfinite(jf)]
        if jf.numel():
            r["jfro_mean"] = max(r["jfro_mean"], float(jf.mean()))
            r["jfro_p99"] = max(r["jfro_p99"], float(torch.quantile(jf, 0.99)))
            r["jfro_max"] = max(r["jfro_max"], float(jf.max()))
        with torch.no_grad():
            k1 = vel(x, t0)
            k2 = vel(x + 0.5 * dt * k1, t0 + 0.5 * dt)
            k3 = vel(x + 0.5 * dt * k2, t0 + 0.5 * dt)
            k4 = vel(x + dt * k3, t0 + dt)
            vn = k1.norm(dim=-1)
            vn = vn[torch.isfinite(vn)]
            if vn.numel():
                r["vmax"] = max(r["vmax"], float(vn.max()))
            x = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        fin = torch.isfinite(x).all(dim=-1)
        r["nonfinite"] = max(r["nonfinite"], float((~fin).float().mean()))
        if bool(fin.any()):
            r["xmax"] = max(r["xmax"], float(x[fin].norm(dim=-1).max()))
    r["dt_jfro_p99"] = dt * r["jfro_p99"]
    r["dt_jfro_max"] = dt * r["jfro_max"]
    return r


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


class StabLogger:
    def __init__(self, log_dir: Path, cnf, probe_x: torch.Tensor, every: int, grad_clip: float):
        self.dir = Path(log_dir)
        (self.dir / "stab_cnf").mkdir(parents=True, exist_ok=True)
        self.f = open(self.dir / "stab_log.jsonl", "a")
        self.cnf = cnf
        self.probe_x = probe_x
        self.every = max(1, int(every))
        self.grad_clip = grad_clip
        self.gen = torch.Generator(device=probe_x.device).manual_seed(12345)
        self.last_good = None
        self.bad_saved = False
        self.reset_epoch()

    def reset_epoch(self):
        self.ep = {"gn_sum": 0.0, "gn_max": 0.0, "n": 0, "clipped": 0, "skipped": 0, "probe": None}

    def _write(self, rec: dict):
        self.f.write(json.dumps({k: _clean(v) for k, v in rec.items()}) + "\n")

    def _cnf_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.cnf.state_dict().items()}

    def step(self, epoch, step, run_id, is_warmup, parts, gn_cnf, gn_all, skipped, flowed, batch):
        with torch.no_grad():
            fl = flowed.detach().float()
            fin = torch.isfinite(fl).all(dim=-1)
            nrm = fl.norm(dim=-1)[fin]
            fmax = float(nrm.max()) if nrm.numel() else float("nan")
            fmin = float(nrm.min()) if nrm.numel() else float("nan")
            nonfin = float((~fin).float().mean())
        rec = {"type": "step", "epoch": epoch, "step": step, "run": run_id, "warmup": bool(is_warmup),
               "sphere": float(parts["sphere"]), "unif": float(parts["unif"]),
               "total": float(parts["total"]), "gn_cnf": gn_cnf, "gn_all": gn_all,
               "clipped": bool(self.grad_clip and math.isfinite(gn_all) and gn_all > self.grad_clip),
               "skipped": bool(skipped), "flowed_max": fmax, "flowed_min": fmin, "flowed_nonfinite": nonfin}
        self._write(rec)
        e = self.ep
        e["n"] += 1
        if math.isfinite(gn_cnf):
            e["gn_sum"] += gn_cnf
            e["gn_max"] = max(e["gn_max"], gn_cnf)
        e["clipped"] += int(rec["clipped"])
        e["skipped"] += int(skipped)
        if skipped and not self.bad_saved:
            self.bad_saved = True
            if self.last_good is not None:
                torch.save(self.last_good, self.dir / "stab_cnf_last_good.pt")
            torch.save({"state": self._cnf_state(), "epoch": epoch, "step": step, "run": run_id},
                       self.dir / "stab_cnf_first_bad.pt")
            torch.save({k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in batch.items()},
                       self.dir / "stab_first_bad_batch.pt")
            self.f.flush()
        if step % self.every == 0:
            self.probe(epoch, step, skipped)

    def probe(self, epoch, step, skipped=False):
        pr = probe_flow(self.cnf, self.probe_x, self.gen)
        pr.update(param_stats(self.cnf))
        rec = {"type": "probe", "epoch": epoch, "step": step, **pr}
        self._write(rec)
        self.ep["probe"] = pr
        if pr["nonfinite"] == 0.0 and not skipped:
            self.last_good = {"state": self._cnf_state(), "epoch": epoch, "step": step}
        self.f.flush()
        return pr

    def end_epoch(self, epoch, is_warmup):
        pr = self.probe(epoch, -1)
        if is_warmup:
            torch.save(self._cnf_state(), self.dir / "stab_cnf" / f"ep{epoch:03d}.pt")
        e = self.ep
        n = max(e["n"], 1)
        summary = {"gn_mean": e["gn_sum"] / n, "gn_max": e["gn_max"], "clip_frac": e["clipped"] / n,
                   "skipped": e["skipped"], "vmax": pr["vmax"], "jfro_p99": pr["jfro_p99"],
                   "dt_jfro_p99": pr["dt_jfro_p99"], "dt_jfro_max": pr["dt_jfro_max"],
                   "probe_nonfinite": pr["nonfinite"], "param_absmax": pr["param_absmax"]}
        self._write({"type": "epoch", "epoch": epoch, "warmup": bool(is_warmup), **summary})
        self.f.flush()
        self.reset_epoch()
        return summary

    def close(self):
        self.f.close()
