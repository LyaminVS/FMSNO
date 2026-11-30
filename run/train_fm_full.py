"""Совместное обучение поля с картой, предобученной на OT-парах.

Для прямой карты передайте --map-type mlp и чекпойнт MLP из run.train_fm_warmup.

Запуск: как run.train, плюс обязательный --fm-ckpt <path>:
    python -m run.train_fm_full --fm-ckpt /work/logs/.../checkpoint_last.pt \
        --dataset-root ... (остальные аргументы train.py как обычно)
"""
import sys

import run.train as T
from run.nf_common import load_pretrained_map


def main():
    argv = sys.argv[1:]
    if "--fm-ckpt" not in argv:
        raise SystemExit("нужен --fm-ckpt <path>")
    i = argv.index("--fm-ckpt")
    ck_path = argv[i + 1]
    del argv[i:i + 2]

    orig_build = T.build_model

    def patched(cfg, device, logger=None):
        model = orig_build(cfg, device, logger) if logger is not None else orig_build(cfg, device)
        return load_pretrained_map(model, ck_path)

    T.build_model = patched
    sys.argv = [sys.argv[0]] + argv
    T.main()


if __name__ == "__main__":
    main()
