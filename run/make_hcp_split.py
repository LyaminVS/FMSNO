"""HCP split по СУБЪЕКТАМ (оба полушария субъекта -> один сплит, без L/R-утечки).

Читает manifest.csv (run,subject,hemi,n_points) из --ds, перемешивает субъектов
фикс-сидом и пишет train_ids.txt/val_ids.txt/test_ids.txt (run-id по строке) в --out.
Имена файлов совпадают с тем, что читает train.py (--split-dir -> train_ids/val_ids).
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, help="папка с manifest.csv")
    ap.add_argument("--out", default=None, help="куда писать *_ids.txt (по умолч. = --ds)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = a.out or a.ds
    os.makedirs(out, exist_ok=True)

    subj2runs: dict[str, list] = defaultdict(list)
    with open(os.path.join(a.ds, "manifest.csv")) as f:
        for row in csv.DictReader(f):
            subj2runs[row["subject"]].append(int(row["run"]))

    subjects = sorted(subj2runs)                       # детерминированная база
    perm = np.random.default_rng(a.seed).permutation(len(subjects))
    subjects = [subjects[i] for i in perm]

    n = len(subjects)
    n_test = round(a.test_frac * n)
    n_val = round(a.val_frac * n)
    test_s = subjects[:n_test]
    val_s = subjects[n_test:n_test + n_val]
    train_s = subjects[n_test + n_val:]

    def dump(name, subs):
        runs = sorted(r for s in subs for r in subj2runs[s])
        with open(os.path.join(out, name), "w") as f:
            f.write("\n".join(map(str, runs)) + "\n")
        return len(subs), len(runs)

    for name, subs in [("train_ids.txt", train_s), ("val_ids.txt", val_s), ("test_ids.txt", test_s)]:
        ns, nr = dump(name, subs)
        print(f"{name}: {ns} subjects -> {nr} runs")
    print(f"split seed={a.seed} subjects={n} -> {out}")


if __name__ == "__main__":
    main()
