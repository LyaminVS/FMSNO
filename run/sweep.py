"""Генератор OFAT-свипа под ZHORES Slurm-array (режим A) — для ОБЕИХ задач.

Ничего НЕ запускает и не висит: разворачивает OFAT-спеку в N самодостаточных
config-файлов (`run_i.json`, каждый = полный TrainConfig), пишет `sweep.sbatch`
(array-скрипт) и `manifest.tsv` (индекс -> что менялось), затем печатает готовые
команды сабмита, нарезанные под лимит очереди ZHORES (<=8 в очереди, <=2 running).

Задача: `--trainer cd` (drag, train_nf_cd.py, база NF_CD_PRESET) или `--trainer field`
(давление/ShapeNet, train.py, база из `--base configs/shapenet_frozen.json`).
run_0 = baseline (база), каждое значение оси меняет ровно одно поле. run_i.json правятся руками.

ЗАПУСКАТЬ НА ЖОРЕС (login-нода), из корня репо `/work/code`:
    python run/sweep.py --trainer field --base configs/shapenet_frozen.json \
        --set dataset_root=/work/shapenet_ds --set split_dir=/work/shapenet_ds \
        --cfg-dir configs/sweep_shapenet --out-root /work/logs/sweep_shapenet \
        --spec my_axes.json
    # -> configs/sweep_shapenet/{run_*.json, sweep.sbatch, manifest.tsv}
    #    печатает: sbatch --array=0-7%2 configs/sweep_shapenet/sweep.sbatch
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.config import TrainConfig

# OFAT-спека по умолчанию: base(run_0) + по одному значению на ось (поля общие для обеих задач).
OFAT_SPEC = {
    "cnf_hidden_width": [128, 512],   # ёмкость CNF: меньше / больше
    "warmup_epochs":    [0],          # нужен ли warmup карты
    "w_sphere_joint":   [3.0],        # вес sphere в joint
    "cnf_lr_scale":     [1.0],        # two-timescale lr
    "unif_kernel":      ["inverse"],  # gaussian vs inverse
    "expand_factor":    [2.0],        # плотность латентного грида
}

TRAINERS = {"cd": "run/train_nf_cd.py", "field": "run/train.py"}

SBATCH_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job}
#SBATCH -p {partition}
#SBATCH --account={account}
#SBATCH --gpus {gpus}
#SBATCH -c {cpus}
#SBATCH --mem 64G
#SBATCH --time {time}
#SBATCH --output={nf}/code/{cfg_rel}/slurm/%A_%a.out
#SBATCH --error={nf}/code/{cfg_rel}/slurm/%A_%a.err

set -euo pipefail
export ID=$SLURM_ARRAY_TASK_ID
NF={nf}
singularity exec --nv --bind $NF:/work $NF/nf.sif bash -c '
  cd /work/code
  mkdir -p {out_root}
  for j in $(seq 0 {pack_m1}); do
    RUN=$((ID*{pack} + j))
    [ $RUN -lt {ntotal} ] || break
    PYTHONPATH=/work/code/neuraloperator python {trainer} \\
      --config {cfg_rel}/run_${{RUN}}.json --log-dir {out_root}/run_${{RUN}} \\
      > {out_root}/run_${{RUN}}.log 2>&1 &
  done
  wait
'
"""


def _check_spec(spec: dict):
    bad = set(spec) - {f.name for f in fields(TrainConfig)}
    if bad:
        raise SystemExit(f"неизвестные поля в спеке: {sorted(bad)}")


def build_runs(base: TrainConfig, spec: dict):
    """OFAT-разворот: [(idx, label, field, value, cfg_dict)]. run_0 = baseline."""
    _check_spec(spec)
    runs = [(0, "baseline", "", "", vars(base).copy())]
    idx = 1
    for field, values in spec.items():
        for v in values:
            cfg = replace(base, **{field: v})
            runs.append((idx, f"{field}={v}", field, v, vars(cfg).copy()))
            idx += 1
    return runs


def build_grid(base: TrainConfig, spec: dict):
    """Полная сетка (декартово произведение осей): по одному рану на каждую комбинацию."""
    _check_spec(spec)
    keys = list(spec)
    runs = []
    for idx, combo in enumerate(itertools.product(*[spec[k] for k in keys])):
        over = dict(zip(keys, combo))
        cfg = replace(base, **over)
        label = ",".join(f"{k}={v}" for k, v in over.items())
        runs.append((idx, label, ";".join(keys), ";".join(map(str, combo)), vars(cfg).copy()))
    return runs


def build_list(base: TrainConfig, spec: list):
    """Явный список ранов: spec = [{overrides}, ...]. Один ран на каждый dict (разнородный набор)."""
    field_names = {f.name for f in fields(TrainConfig)}
    runs = []
    for idx, over in enumerate(spec):
        bad = set(over) - field_names
        if bad:
            raise SystemExit(f"run {idx}: неизвестные поля {sorted(bad)}")
        cfg = replace(base, **over)
        label = ",".join(f"{k}={v}" for k, v in over.items()) or "baseline"
        runs.append((idx, label, ";".join(over), ";".join(map(str, over.values())), vars(cfg).copy()))
    return runs


def coerce(cur, v: str):
    """Привести строку CLI-значения к типу поля (по текущему значению базы)."""
    if v.lower() == "none":
        return None
    if isinstance(cur, bool):
        return v.lower() in ("1", "true", "yes")
    if isinstance(cur, int) and not isinstance(cur, bool):
        return int(v)
    if isinstance(cur, float):
        return float(v)
    return v


def main():
    p = argparse.ArgumentParser(description="OFAT sweep-генератор под ZHORES Slurm-array (field | cd).")
    p.add_argument("--trainer", choices=list(TRAINERS), default="cd",
                   help="cd=train_nf_cd.py (drag), field=train.py (давление/ShapeNet)")
    p.add_argument("--base", default=None,
                   help="JSON базового конфига (напр. configs/shapenet_frozen.json). "
                        "По умолчанию: cd -> NF_CD_PRESET; field -> ОБЯЗАТЕЛЕН")
    p.add_argument("--cfg-dir", default=None, help="куда писать run_*.json (по умолч. configs/sweep_<trainer>)")
    p.add_argument("--out-root", default=None, help="/work-путь для --log-dir (по умолч. /work/logs/sweep_<trainer>)")
    p.add_argument("--spec", default=None, help="JSON {field: [values]}; по умолч. встроенная OFAT_SPEC")
    p.add_argument("--grid", action="store_true",
                   help="полная сетка (декартово произведение осей) вместо OFAT")
    p.add_argument("--list", default=None,
                   help="JSON-СПИСОК [{overrides}, ...] — явный разнородный набор ранов (точки+сиды)")
    p.add_argument("--set", action="append", default=[], metavar="field=value",
                   help="зафиксировать поле базы для ВСЕХ ранов (напр. dataset_root=/work/shapenet_ds); повторяемо")
    p.add_argument("--max-run", type=int, default=2, help="max одновременно running (ZHORES=2 -> %%2)")
    p.add_argument("--max-queue", type=int, default=8, help="max всего в очереди (ZHORES=8 -> размер пачки)")
    p.add_argument("--pack", type=int, default=1,
                   help="ранов на ОДИН GPU-job: >1 пакует N ранов в фоне на 1 карту (wait). "
                        "Только для мелких моделей (ShapeNet ~2ГБ/ран); AhmedML не влезет -> pack=1")
    p.add_argument("--cpus", type=int, default=8, help="-c на job (делится между pack-ранами)")
    # cluster (ЖОРЕС): bind $NF:/work, sif=$NF/nf.sif, код в /work/code
    p.add_argument("--nf", default="/gpfs/gpfs0/vasilii.liamin/nf", help="хост-корень (bind в /work, там же nf.sif)")
    p.add_argument("--partition", default="ais-gpu")
    p.add_argument("--account", default="pismwopl")
    p.add_argument("--gpus", default="1")
    p.add_argument("--time", default="2-00:00:00",
                   help="Slurm --time на ран. DefaultTime ais-gpu=1ч убьёт без явного --time; потолок 6 дней")
    args = p.parse_args()

    cfg_dir = Path(args.cfg_dir or f"configs/sweep_{args.trainer}")
    if cfg_dir.is_absolute():
        raise SystemExit("--cfg-dir должен быть ОТНОСИТЕЛЬНЫМ (от /work/code), напр. configs/sweep_ss")
    out_root = args.out_root or f"/work/logs/sweep_{args.trainer}"

    # база: из --base JSON поверх дефолтов TrainConfig, либо NF_CD_PRESET (cd)
    if args.base:
        with open(args.base) as f:
            base = replace(TrainConfig(), **json.load(f))
    elif args.trainer == "cd":
        from run.train_nf_cd import NF_CD_PRESET
        base = NF_CD_PRESET
    else:
        raise SystemExit("--trainer field требует --base (напр. configs/shapenet_frozen.json)")

    # фиксированные --set поверх базы
    ftypes = {f.name for f in fields(TrainConfig)}
    fixed = {}
    for kv in args.set:
        if "=" not in kv:
            raise SystemExit(f"--set ожидает field=value, получено: {kv!r}")
        k, v = kv.split("=", 1)
        if k not in ftypes:
            raise SystemExit(f"--set: неизвестное поле {k!r}")
        fixed[k] = coerce(getattr(base, k), v)
    base = replace(base, **fixed)

    if args.list:
        runs = build_list(base, json.load(open(args.list)))
    else:
        spec = json.load(open(args.spec)) if args.spec else OFAT_SPEC
        runs = build_grid(base, spec) if args.grid else build_runs(base, spec)

    (cfg_dir / "slurm").mkdir(parents=True, exist_ok=True)
    cfg_dir_abs = str(cfg_dir.resolve())

    # 1) N самодостаточных config.json (= валидные --config входы тренера)
    for idx, label, field, value, cfg_dict in runs:
        with open(cfg_dir / f"run_{idx}.json", "w") as f:
            json.dump(cfg_dict, f, indent=2, ensure_ascii=False)

    # 2) manifest.tsv (индекс -> что менялось)
    with open(cfg_dir / "manifest.tsv", "w") as f:
        f.write("idx\tlabel\tfield\tvalue\n")
        for idx, label, field, value, _ in runs:
            f.write(f"{idx}\t{label}\t{field}\t{value}\n")

    # 3) sweep.sbatch (array-скрипт под /work-схему; один task = pack ранов на 1 GPU)
    n = len(runs)
    n_tasks = -(-n // args.pack)  # ceil(n / pack): столько GPU-job'ов
    sbatch = SBATCH_TEMPLATE.format(
        job=f"nf_{args.trainer}_sweep", partition=args.partition, account=args.account,
        gpus=args.gpus, cpus=args.cpus, time=args.time, nf=args.nf,
        trainer=TRAINERS[args.trainer], cfg_rel=str(cfg_dir), out_root=out_root,
        pack=args.pack, pack_m1=args.pack - 1, ntotal=n,
    )
    with open(cfg_dir / "sweep.sbatch", "w") as f:
        f.write(sbatch)

    # --- отчёт + команды сабмита, нарезанные под лимит очереди ---
    print(f"[sweep:{args.trainer}] {n} ранов -> {cfg_dir}/  (run_0..run_{n-1}.json, sweep.sbatch, manifest.tsv)")
    for idx, label, *_ in runs:
        print(f"    run_{idx}: {label}")
    print(f"[cfg] база: {'--base ' + args.base if args.base else 'NF_CD_PRESET'} | "
          f"тренер: {TRAINERS[args.trainer]} | out: {out_root}/run_<ID>")
    if args.pack > 1:
        print(f"[pack] {args.pack} ранов/GPU-job -> {n_tasks} task'ов (индекс task j = раны "
              f"[j*{args.pack} .. j*{args.pack}+{args.pack-1}]); лог рана -> {out_root}/run_<ID>.log")

    print(f"\n[submit] лимит ZHORES: <= {args.max_queue} в очереди, <= {args.max_run} running")
    chunk = args.max_queue
    n_batches = (n_tasks + chunk - 1) // chunk
    for b, start in enumerate(range(0, n_tasks, chunk)):
        end = min(start + chunk, n_tasks) - 1
        note = "" if b == 0 else "   # когда предыдущая пачка опустеет"
        print(f"  sbatch --array={start}-{end}%{args.max_run} {cfg_dir}/sweep.sbatch{note}")
    if n_batches > 1:
        print(f"  ({n_batches} пачки — режим A: подаёшь следующую по мере освобождения очереди)")


if __name__ == "__main__":
    main()
