"""Scaling figure for the paper (figures/scaling_cost.png): end-to-end inference time and peak
GPU memory vs number of surface points, ours (CNF+FNO) vs OTNO(Plan). Data: Zhores
logs/bench/nf_allimg.csv and otno_full2.csv (A100-80GB, eval mode, both in one container).
N <= 8k real meshes, larger N synthetic surfaces. Run: python run/plot_scaling.py [out.png]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# N, time_s, peak_gb
NF = [(2000, 0.02831, 0.2005), (8000, 0.05713, 0.2688), (32000, 0.20702, 0.6954),
      (128000, 0.78262, 2.4516), (256000, 1.55770, 5.3663), (512000, 3.01956, 9.4569),
      (1000000, 6.10300, 20.6283), (2000000, 12.00455, 41.0816)]
OT = [(2000, 0.20829, 0.7043), (8000, 0.47101, 3.3408), (32000, 2.80199, 4.2658),
      (128000, 36.86932, 4.2798), (256000, 141.09479, 4.3036), (512000, 555.50428, 6.3185),
      (1000000, 2162.52518, 13.5315)]
nf = np.array(NF); ot = np.array(OT)
C_NF, C_OT = "#e08a1e", "#3a7bbf"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
LW, MS = 2.2, 7

# --- left: time (reference slopes anchored at the first OTNO point, as in the original figure)
ax1.loglog(nf[:, 0], nf[:, 1], "o-", color=C_NF, lw=LW, ms=MS, label="ours (full forward)")
ax1.loglog(ot[:, 0], ot[:, 1], "s-", color=C_OT, lw=LW, ms=MS, label="OTNO (full forward)")
Ns = np.geomspace(2e3, 4e6, 128)
reference_n, reference_time = ot[0, :2]
fft_guide = reference_time * Ns * np.log(Ns) / (reference_n * np.log(reference_n))
ax1.loglog(Ns, ot[0, 1] * (Ns / ot[0, 0]) ** 2, "--", color="#a9b4c4", lw=1.1)
ax1.loglog(Ns, fft_guide, "--", color="#a9b4c4", lw=1.1)
ax1.text(3.0e6, ot[0, 1] * (3.0e6 / ot[0, 0]) ** 2 * 1.6, r"$\propto N^2$", color="#9aa6b8", fontsize=9, ha="right", style="italic")
ax1.annotate(r"$\propto N\log N$", xy=(Ns[-1], fft_guide[-1]),
             xytext=(0, 4), textcoords="offset points", ha="right", color="#65758c", fontsize=9)
i = list(nf[:, 0]).index(1e6); j = list(ot[:, 0]).index(1e6)
ax1.annotate("", xy=(1e6, nf[i, 1]), xytext=(1e6, ot[j, 1]),
             arrowprops=dict(arrowstyle="<->", color="0.35", lw=1.3))
ax1.text(1.2e6, np.sqrt(nf[i, 1] * ot[j, 1]), f"{ot[j, 1] / nf[i, 1]:.0f}$\\times$",
         fontsize=11, fontweight="bold", color="0.3", va="center")
ax1.set_title("Inference time"); ax1.set_xlabel("number of mesh points $N$"); ax1.set_ylabel("time, s")
ax1.set_ylim(1e-2, 3e6); ax1.set_xlim(1.3e3, 5e6)
ax1.set_yticks([1e0, 1e2, 1e4, 1e6])
ax1.grid(True, which="major", ls=":", alpha=0.6); ax1.legend(loc="upper left", fontsize=9)

# --- right: memory
ax2.loglog(nf[:, 0], nf[:, 2], "o-", color=C_NF, lw=LW, ms=MS, label="ours")
ax2.loglog(ot[:, 0], ot[:, 2], "s-", color=C_OT, lw=LW, ms=MS, label="OTNO")
# Offset the slope guide from both curves so it stays distinct from the measurements.
guide_points = np.array([64_000, 2_000_000])
guide_memory_gb = 5.0 * guide_points / 1_000_000
ax2.loglog(guide_points, guide_memory_gb, "--", color="#758399", lw=1.1)
ax2.annotate(r"$\propto N$", xy=(guide_points[-1], guide_memory_gb[-1]),
             xytext=(3, 0), textcoords="offset points", va="center", color="#65758c", fontsize=9)
ax2.axhline(80, ls="--", color="#c03030", lw=1.0)
ax2.plot([8e6], [80], "x", color="#c03030", ms=10, mew=2.2)
ax2.text(1.5e7, 80 * 1.35, "80 GB (A100) $\\rightarrow$ ours OOM @ 8M", color="#c03030", fontsize=8, ha="right")
ax2.set_title("Peak GPU memory"); ax2.set_xlabel("number of mesh points $N$"); ax2.set_ylabel("peak GPU, GB")
ax2.set_ylim(0.15, 2e2); ax2.set_xlim(1.3e3, 1.6e7)
ax2.grid(True, which="major", ls=":", alpha=0.6); ax2.legend(loc="upper left", fontsize=9)

fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else "NormilisingFlowNO/figures/scaling_cost.png"
fig.savefig(out, dpi=200)
print("saved", out)
