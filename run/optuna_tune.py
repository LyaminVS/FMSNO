"""Универсальный Optuna-тюнер поверх run/train.py. Датасет-агностичен: меняешь
--base-config (полный/partial TrainConfig-JSON с фикс. датасетом+бэкбоном) — крутит
на любом датасете. Каждый trial = train.py с сэмплированными NF-ручками; objective =
best_val_relL2 из summary.json (minimize).

Параллельно: несколько воркеров на ОДИН --storage (JournalStorage, безопасен на GPFS)
+ --study-name. MaxTrialsCallback останавливает study на N завершённых суммарно.

Search space (NF тренинг/карта-ручки, датасет-независимы):
  w_sphere_joint 1..10 | w_unif 0.3..5(log) | cnf_lr_scale 0.03..1(log) |
  lr 3e-4..2e-3(log) | cnf_freeze_epochs 0..10 | cnf_ramp_epochs 0..10 |
  grad_clip 0.5..5 | scheduler {cosine,steplr}

Запуск (в контейнере, optuna в pylibs_opt):
  python -m run.optuna_tune --base-config configs/optuna_shapenet_base.json \
    --study-name sn12m --storage /work/optuna/sn12m.journal \
    --n-trials 20 --log-root /work/logs/optuna_sn12m
Отчёт: тот же вызов + --report (печатает лучший trial, без запуска новых).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import optuna
from optuna.study import MaxTrialsCallback
from optuna.trial import TrialState


def make_storage(path):
    """JournalStorage поверх файла — безопасен для параллельных воркеров на GPFS/NFS."""
    from optuna.storages import JournalStorage
    try:
        from optuna.storages.journal import JournalFileBackend  # optuna>=4
        backend = JournalFileBackend(str(path))
    except ImportError:
        from optuna.storages import JournalFileStorage         # optuna 3.x
        backend = JournalFileStorage(str(path))
    return JournalStorage(backend)


def sample_config(trial, base):
    cfg = dict(base)
    cfg["w_sphere_joint"] = trial.suggest_float("w_sphere_joint", 1.0, 10.0)
    cfg["w_unif"] = trial.suggest_float("w_unif", 0.3, 5.0, log=True)
    cfg["cnf_lr_scale"] = trial.suggest_float("cnf_lr_scale", 0.03, 1.0, log=True)
    cfg["lr"] = trial.suggest_float("lr", 3e-4, 2e-3, log=True)
    cfg["cnf_freeze_epochs"] = trial.suggest_int("cnf_freeze_epochs", 0, 10)
    cfg["cnf_ramp_epochs"] = trial.suggest_int("cnf_ramp_epochs", 0, 10)
    cfg["grad_clip"] = trial.suggest_float("grad_clip", 0.5, 5.0)
    cfg["scheduler"] = trial.suggest_categorical("scheduler", ["cosine", "steplr"])
    return cfg


def make_objective(base, log_root):
    def objective(trial):
        cfg = sample_config(trial, base)
        tdir = Path(log_root) / ("trial_%d" % trial.number)
        tdir.mkdir(parents=True, exist_ok=True)
        cfgf = tdir / "trial_config.json"
        json.dump(cfg, open(cfgf, "w"), indent=2)
        cmd = [sys.executable, "run/train.py", "--config", str(cfgf),
               "--log-dir", str(tdir), "--device", "cuda"]
        print("[trial %d] %s" % (trial.number,
              {k: cfg[k] for k in ("w_sphere_joint", "w_unif", "cnf_lr_scale", "lr",
                                   "cnf_freeze_epochs", "cnf_ramp_epochs", "grad_clip",
                                   "scheduler")}), flush=True)
        subprocess.run(cmd)
        summ = tdir / "summary.json"
        if not summ.exists():
            print("[trial %d] нет summary.json -> inf" % trial.number, flush=True)
            return float("inf")
        val = json.load(open(summ)).get("best_val_relL2")
        print("[trial %d] best_val_relL2 = %s" % (trial.number, val), flush=True)
        return float(val) if val is not None else float("inf")
    return objective


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-config", required=True)
    p.add_argument("--study-name", required=True)
    p.add_argument("--storage", required=True, help="путь к journal-файлу (общий для воркеров)")
    p.add_argument("--n-trials", type=int, default=20, help="целевое число завершённых trial (суммарно)")
    p.add_argument("--log-root", required=True)
    p.add_argument("--report", action="store_true", help="только печать лучшего, без запуска")
    a = p.parse_args()
    Path(a.log_root).mkdir(parents=True, exist_ok=True)
    Path(a.storage).parent.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name=a.study_name, storage=make_storage(a.storage),
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=42),
        load_if_exists=True)

    if a.report:
        done = [t for t in study.trials if t.state == TrialState.COMPLETE]
        print("завершено trial: %d" % len(done))
        if done:
            print("BEST value: %.4f%%" % (study.best_value * 100))
            print("BEST params:\n" + json.dumps(study.best_params, indent=2))
        return

    base = json.load(open(a.base_config))
    study.optimize(make_objective(base, a.log_root),
                   callbacks=[MaxTrialsCallback(a.n_trials, states=(TrialState.COMPLETE,))])
    print("DONE. best %.4f%% params %s" % (study.best_value * 100, study.best_params), flush=True)


if __name__ == "__main__":
    main()
