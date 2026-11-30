"""Eval a finished NF-Cd run on its BEST-val checkpoint (test@best, not test@ep-last).

Usage: python run/eval_cd_best.py <run_dir>   # dir with config.json + nf_cd_best.pt
Prints TEST R2 computed on nf_cd_best.pt over the same fixed test split.
"""
import sys, os, json, torch
from pathlib import Path
from dataclasses import fields

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.config import TrainConfig
from run.nf_common import build_model
from run.train_nf_cd import evaluate, split_runs
from utils.drivaer_cd import DrivAerCdDataset, discover_runs

rd = sys.argv[1]
d = json.load(open(os.path.join(rd, "config.json")))
fn = {f.name for f in fields(TrainConfig)}
cfg = TrainConfig(**{k: v for k, v in d.items() if k in fn})
cfg.fno_modes = tuple(cfg.fno_modes)
if len(sys.argv) > 2:                 # override пути данных (для запуска на др. машине)
    cfg.dataset_root = sys.argv[2]
    cfg.split_dir = sys.argv[2]
dev = "cuda" if torch.cuda.is_available() else "cpu"

model = build_model(cfg, dev)
ck = torch.load(os.path.join(rd, "nf_cd_best.pt"), map_location=dev)
sd = ck["model"]
meta = sd.pop("_metadata", None)      # кросс-версия torch кладёт _metadata ключом — вернуть как атрибут
if meta is not None:
    try: sd._metadata = meta
    except Exception: pass
model.load_state_dict(sd); model.eval()
cd_mean, cd_std = ck["cd_mean"], ck["cd_std"]

runs = discover_runs(cfg.dataset_root)
if len(sys.argv) > 2:            # override-папка = только тест-набор → ВСЕ npz как тест (обход split-fallback)
    te = sorted(runs)
else:
    tr, va, te = split_runs(runs, cfg)
test_ds = DrivAerCdDataset(runs=te, dataset_root=cfg.dataset_root)
uk, ut, ums = cfg.unif_kernel, cfg.unif_t, cfg.unif_max_samples
mse, mae, mx, r2, _, _ = evaluate(test_ds, model, cd_mean, cd_std, uk, dev, ut, ums)
print(f"[{rd}] best-epoch {ck.get('epoch')} | TEST@best  R2 {r2:.4f}  MSE {mse:.3e}  MAE {mae:.5f}  MaxAE {mx:.5f}  | n_test {len(te)}")
