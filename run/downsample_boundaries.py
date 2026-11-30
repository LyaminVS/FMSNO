"""Воксельное прореживание boundary AhmedML -> datasets/ahmedml_ds/run_{run}.npz.

Запуск локально (из корня проекта):
    python -m run.downsample_boundaries --start 1 --end 500
Нужны только скачанные boundary_{run}.vtp в datasets/ahmedml/run_{run}/.
Прореживание детерминированное (воксель 0.0066, без random); готовые пропускаются.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config import DEFAULT_DATASET_ROOT, DEFAULT_DS_ROOT, DEFAULT_VOXEL_SIZE
from utils.voxel_downsampling import downsample_run


def main() -> None:
    p = argparse.ArgumentParser(description="Voxel-downsample AhmedML boundaries (OTNO-matching).")
    p.add_argument("--start", type=int, default=1, help="first run")
    p.add_argument("--end", type=int, default=1, help="last run (inclusive)")
    p.add_argument("--src-root", default=str(DEFAULT_DATASET_ROOT), help="raw boundary root")
    p.add_argument("--dest-root", default=str(DEFAULT_DS_ROOT), help="downsampled npz output")
    p.add_argument("--voxel", type=float, default=DEFAULT_VOXEL_SIZE)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    ok = 0
    t0 = time.time()
    for run in range(args.start, args.end + 1):
        t = time.time()
        try:
            out = downsample_run(run, args.src_root, args.dest_root, args.voxel, args.overwrite)
            import numpy as np
            n = int(np.load(out)["points"].shape[0])
            print(f"run {run}: {out}  ({n} pts, {time.time() - t:.1f}s)", flush=True)
            ok += 1
        except FileNotFoundError as exc:
            print(f"run {run}: SKIP {exc}", flush=True)
    print(f"done {ok} runs in {time.time() - t0:.1f}s -> {args.dest_root}", flush=True)


if __name__ == "__main__":
    main()
