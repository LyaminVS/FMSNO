import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.continuous_nf import MeshCNF, TimeDependentVelocityMLP
from utils.ahmedml_surface import AhmedMLSurfaceDataset

D = Path(sys.argv[1])
dev = torch.device("cuda")
cfg = json.loads((D / "config.json").read_text())
torch.backends.cuda.matmul.allow_tf32 = False


def P(*a):
    print(*a, flush=True)


def mk(solver="rk4", steps=8):
    v = TimeDependentVelocityMLP(3, tuple([cfg["cnf_hidden_width"]] * cfg["cnf_hidden_layers"]),
                                 cfg["cnf_time_embed_dim"])
    return MeshCNF(velocity_net=v, solver=solver, num_ode_steps=steps, use_adjoint=False).to(dev)


def unwrap(o):
    return o["state"] if isinstance(o, dict) and "state" in o else o


lg = torch.load(D / "stab_cnf_last_good.pt", map_location="cpu")
fb = torch.load(D / "stab_cnf_first_bad.pt", map_location="cpu")
batch = torch.load(D / "stab_first_bad_batch.pt", map_location="cpu")
last = torch.load(D / "checkpoint_last.pt", map_location="cpu")["model"]
last_cnf = {k[len("cnf."):]: v for k, v in last.items() if k.startswith("cnf.") and torch.is_tensor(v)}
states = {"ep036": torch.load(D / "stab_cnf/ep036.pt", map_location="cpu"),
          f"last_good(e{lg['epoch']}s{lg['step']})": unwrap(lg),
          f"first_bad(e{fb['epoch']}s{fb['step']})": unwrap(fb),
          "ep037": torch.load(D / "stab_cnf/ep037.pt", map_location="cpu"),
          "ep050": torch.load(D / "stab_cnf/ep050.pt", map_location="cpu")}

P("=== 1. state_dict: не-finite тензоры, буферы, отличия")
P("ключи cnf:", len(unwrap(fb)), "| не-cnf ключи в checkpoint_last:", len(last) - len(last_cnf))
m0 = mk()
P("buffers в MeshCNF:", [n for n, _ in m0.named_buffers()])
for name, sd in states.items():
    bad = [k for k, v in sd.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    amax = max(float(v.abs().max()) for v in sd.values() if v.is_floating_point())
    P(f"{name:26s} nonfinite={bad} absmax={amax:.4f}")
nonfin_last = [k for k, v in last.items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]
P("checkpoint_last (вся модель) nonfinite:", nonfin_last)
P("ep050 == cnf из checkpoint_last:", all(torch.equal(states["ep050"][k], last_cnf[k]) for k in last_cnf))
names = list(states)
for a, b in [(names[0], names[1]), (names[1], names[2]), (names[2], names[3]), (names[3], names[4])]:
    rel = max(float((states[a][k] - states[b][k]).norm() / states[a][k].norm().clamp_min(1e-12))
              for k in states[a] if states[a][k].is_floating_point())
    P(f"max rel diff {a} -> {b}: {rel:.3e}")


def rk4_manual(vel, x, steps):
    dt = 1.0 / steps
    traj = [x]
    for k in range(steps):
        t0 = torch.tensor(k * dt, device=x.device)
        k1 = vel(x, t0)
        k2 = vel(x + 0.5 * dt * k1, t0 + 0.5 * dt)
        k3 = vel(x + 0.5 * dt * k2, t0 + 0.5 * dt)
        k4 = vel(x + dt * k3, t0 + dt)
        x = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        traj.append(x)
    return x, traj


def stats(x):
    n = x.double().norm(dim=-1).flatten()
    fin = torch.isfinite(n)
    sph = float(((n[fin] - 1) ** 2).mean()) if fin.any() else float("nan")
    return (f"|x| max={float(n[fin].max()) if fin.any() else float('nan'):.3e} "
            f"n(|x|>2)={int((n > 2).sum())} n(|x|>1e3)={int((n > 1e3).sum())} "
            f"nonfinite={int((~fin).sum())} sphere(float64)={sph:.3e}")


V = batch["vertices"].to(dev).float()
P(f"\n=== 2. батч первого пропуска: run={int(batch['run'][0]) if 'run' in batch else '?'} N={V.shape[1]}")
P("vertices |x| max=%.4f" % float(V.norm(dim=-1).max()))
with torch.no_grad():
    for name, sd in states.items():
        m = mk()
        m.load_state_dict(sd)
        y_td, _ = m(V)
        y_man, _ = rk4_manual(m.velocity_net, V, 8)
        P(f"{name:26s} torchdiffeq-rk4: {stats(y_td)}")
        P(f"{'':26s} manual-rk4     : {stats(y_man)}")

P("\n=== 3. улетающие точки (torchdiffeq rk4-8): где, спектр якобиана, радиальная производная")


def escape_analysis(sd_state, tag, cars_list, save=None):
    m = mk()
    m.load_state_dict(sd_state)
    vel = m.velocity_net
    dt = 1.0 / 8
    allev, allrad, allsp, rows = [], [], [], []
    for rid, v in cars_list:
        v = v[None].to(dev)
        with torch.no_grad():
            _, _, tr = m(v, return_intermediates=True)
        n = tr[-1].double().norm(dim=-1)[0]
        esc = torch.nonzero((n > 2) | ~torch.isfinite(n)).flatten()
        if not esc.numel():
            continue
        norms = torch.stack([t[0, esc].double().norm(dim=-1) for t in tr])
        jump = []
        for j in range(esc.numel()):
            big = torch.nonzero(norms[:, j] > 2).flatten()
            jump.append(int(big[0]) if big.numel() else -1)
        first = min(x for x in jump if x >= 0)
        k = max(first - 1, 0)
        pts = tr[k][0, esc]
        t0 = torch.tensor(k * dt, device=dev)
        f = lambda p: vel(p[None], t0)[0]
        J = torch.func.vmap(torch.func.jacrev(f))(pts).double()
        ev = torch.linalg.eigvals(J)
        rhat = (pts / pts.norm(dim=-1, keepdim=True)).double()
        rad = torch.einsum("ni,nij,nj->n", rhat, J, rhat)
        allev.append(ev)
        allrad.append(rad)
        x0 = v[0]
        dd = torch.cdist(x0[esc], x0)
        sp = dd.topk(9, largest=False).values[:, 1:].mean(1)
        allsp.append(sp)
        rows.append((rid, int(esc.numel()), first, [round(float(q), 3) for q in x0[esc].mean(0)]))
        if save is not None:
            save.append({"run": rid, "idx": esc.cpu(), "x0": x0[esc].cpu(), "norms": norms.cpu()})
    if not rows:
        P(f"{tag}: улетающих точек нет")
        return
    ev = torch.cat(allev)
    rad = torch.cat(allrad)
    sp = torch.cat(allsp)
    lam = ev[torch.arange(ev.shape[0]), ev.abs().argmax(-1)]
    P(f"{tag}: машин с улётом {len(rows)}/{len(cars_list)}, точек {ev.shape[0]}")
    P("  (run, n_esc, шаг первого |x|>2, центр улетающих)", rows[:8])
    P(f"  доминирующее λ·dt (на шаге перед улётом): Re med={float(dt*lam.real.median()):.2f} "
      f"p05={float(dt*torch.quantile(lam.real,0.05)):.2f} p95={float(dt*torch.quantile(lam.real,0.95)):.2f} "
      f"|Im| med={float(dt*lam.imag.abs().median()):.2f} | доля Re<0: {float((lam.real<0).double().mean()):.2f}")
    P(f"  |λ|·dt med={float(dt*lam.abs().median()):.2f} max={float(dt*lam.abs().max()):.2f}")
    P(f"  радиальная производная r·J·r ·dt: med={float(dt*rad.median()):.2f} "
      f"p05={float(dt*torch.quantile(rad,0.05)):.2f} p95={float(dt*torch.quantile(rad,0.95)):.2f}")
    P(f"  шаг kNN(8) у улетающих: med={float(sp.median()):.4e}")


def baseline_spectrum(sd_state, cars_list, n=2048):
    m = mk()
    m.load_state_dict(sd_state)
    vel = m.velocity_net
    dt = 1.0 / 8
    evs, rads, sps = [], [], []
    g = torch.Generator(device=dev).manual_seed(0)
    for rid, v in cars_list[:10]:
        v = v[None].to(dev)
        with torch.no_grad():
            _, _, tr = m(v, return_intermediates=True)
        idx = torch.randperm(v.shape[1], device=dev, generator=g)[:n // 10]
        for k in (0, 4, 7):
            pts = tr[k][0, idx]
            ok = pts.norm(dim=-1) < 2
            pts = pts[ok]
            t0 = torch.tensor(k * dt, device=dev)
            J = torch.func.vmap(torch.func.jacrev(lambda p: vel(p[None], t0)[0]))(pts).double()
            ev = torch.linalg.eigvals(J)
            evs.append(ev[torch.arange(ev.shape[0]), ev.abs().argmax(-1)])
            rh = (pts / pts.norm(dim=-1, keepdim=True)).double()
            rads.append(torch.einsum("ni,nij,nj->n", rh, J, rh))
        dd = torch.cdist(v[0, idx], v[0])
        sps.append(dd.topk(9, largest=False).values[:, 1:].mean(1))
    lam = torch.cat(evs)
    rad = torch.cat(rads)
    P(f"  типичные точки (шаги 0/4/7): Re(λ)·dt med={float(dt*lam.real.median()):.2f} "
      f"p01={float(dt*torch.quantile(lam.real,0.01)):.2f} |λ|·dt med={float(dt*lam.abs().median()):.2f} "
      f"p99={float(dt*torch.quantile(lam.abs(),0.99)):.2f} | r·J·r·dt med={float(dt*rad.median()):.2f} "
      f"p01={float(dt*torch.quantile(rad,0.01)):.2f}")
    P(f"  шаг kNN(8) у типичных: med={float(torch.cat(sps).median()):.4e}")


sd_ = Path(cfg["split_dir"])
train_runs = [int(x) for x in open(sd_ / "train_ids.txt") if x.strip().isdigit()]
ds = AhmedMLSurfaceDataset(runs=train_runs, dataset_root=cfg["dataset_root"], n_points=cfg["n_points"],
                           field=cfg["field"], seed=cfg["seed"], cache_mode=cfg["cache_mode"])
g = torch.Generator().manual_seed(0)
idxs = [0] + torch.randperm(len(ds), generator=g)[:59].tolist()
cars = [(ds.runs[i] if hasattr(ds, "runs") else i, ds[i]["vertices"].float()) for i in idxs]
batch_car = [(int(batch["run"][0]), V[0].cpu())]

saved = []
escape_analysis(unwrap(fb), "first_bad батч 3902", batch_car)
escape_analysis(unwrap(fb), "first_bad 60 машин", cars, save=saved)
baseline_spectrum(unwrap(fb), cars)
escape_analysis(states["ep037"], "ep037 60 машин", cars)
baseline_spectrum(states["ep037"], cars)
P("--- контроль: last_good (до взрыва) — спектр типичных и максимум по всем точкам 10 машин")
baseline_spectrum(unwrap(lg), cars)
baseline_spectrum(states["ep036"], cars)
torch.save(saved, D / "stab_escape_points_first_bad.pt")

P("\n=== 4. солверы на всём батче (first_bad и ep050)")
for tag in [names[2], "ep050"]:
    for solver, steps in [("rk4", 8), ("rk4", 16), ("rk4", 32), ("rk4", 64), ("dopri5", None)]:
        m = mk(solver, steps)
        m.load_state_dict(states[tag])
        try:
            with torch.no_grad():
                y, _ = m(V)
            P(f"{tag:26s} {solver}-{steps}: {stats(y)}")
        except Exception as e:
            P(f"{tag:26s} {solver}-{steps}: ERROR {type(e).__name__}: {str(e)[:150]}")

P("done")
