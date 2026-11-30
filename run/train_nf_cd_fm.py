"""Train the drag predictor with a map pretrained on OT correspondences.

For a direct endpoint map, pass --map-type mlp and its run.train_fm_warmup checkpoint.

Usage: as run.train_nf_cd plus the mandatory --fm-ckpt <path>:
    python -m run.train_nf_cd_fm --fm-ckpt /work/logs/.../checkpoint_last.pt \
        --dataset-root ... (other train_nf_cd.py arguments as usual)
"""
import sys

import run.train_nf_cd as TC
from run.nf_common import load_pretrained_map as load_cnf_from_fm


def main():
    argv = sys.argv[1:]
    if "--fm-ckpt" not in argv:
        raise SystemExit("--fm-ckpt <path> is required")
    i = argv.index("--fm-ckpt")
    ck_path = argv[i + 1]
    del argv[i:i + 2]

    orig_build = TC.build_model

    def patched(cfg, device, logger=None):
        model = orig_build(cfg, device, logger) if logger is not None else orig_build(cfg, device)
        return load_cnf_from_fm(model, ck_path)

    TC.build_model = patched
    sys.argv = [sys.argv[0]] + argv
    TC.main()


if __name__ == "__main__":
    main()
