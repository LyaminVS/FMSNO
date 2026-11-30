"""Конвертер ahmedml_ot (OTNO-формат) -> NF surface-формат (points/normals/pmean).

Берёт из run_*_ot.npz поверхность, которую OTNO использует как target
(target=points, target_normals=normals, target_pmean=pmean), и пишет run_N.npz,
который читает AhmedMLSurfaceDataset. Так NF учится на ТЕХ ЖЕ мешах/сплите, что OTNO
-> честный matched-ран AhmedML давления.

Запуск (на ironman, вне контейнера python не нужен — только numpy):
    python run/ot_to_nf_ahmedml.py --ot-dir datasets/ahmedml_ot --out datasets/ahmedml_ds
"""
import argparse
import glob
import os
import re

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ot-dir", default="datasets/ahmedml_ot")
    p.add_argument("--out", default="datasets/ahmedml_ds")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(args.ot_dir, "run_*_ot.npz")))
    if not fs:
        raise SystemExit(f"no run_*_ot.npz in {args.ot_dir}")
    n = 0
    for f in fs:
        rid = re.search(r"run_(\d+)_ot", os.path.basename(f)).group(1)
        out = os.path.join(args.out, f"run_{rid}.npz")
        if os.path.exists(out) and not args.overwrite:
            continue
        d = np.load(f)
        # target = нормализованная поверхность; вернём в физические координаты (как ждёт NF surface)
        pts = d["target"].astype(np.float32)
        if "scale" in d.files and "center" in d.files:
            pts = pts * np.float32(d["scale"]) + d["center"].astype(np.float32).reshape(1, 3)
        np.savez_compressed(
            out,
            points=pts,
            normals=d["target_normals"].astype(np.float32),
            pmean=d["target_pmean"].astype(np.float32).reshape(-1),
        )
        n += 1
    print(f"wrote {n} NF-format runs -> {args.out} (of {len(fs)} OT files)", flush=True)


if __name__ == "__main__":
    main()
