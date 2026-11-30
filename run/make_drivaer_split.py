"""Официальный DrivAerNet++ split (design_ids) -> run-id split для наших тренеров.

Читает manifest.csv (run,design,cd) из drivaer_ds (его пишет preprocess_drivaer.py)
и официальные {train,val,test}_design_ids.txt, отображает design -> сквозной run-id
и пишет train.txt/val.txt/test.txt (по одному run-id в строке) в --out. Оба тренера
(NF train_nf_cd, OTNO train_otno_cd) читают их как фикс-сплит --split-dir -> NF и OTNO
делят ОДИН официальный сплит (сопоставимо с бенчмарком DrivAerNet++).

Запуск (там же, где manifest.csv --- Windows/мак, python3):
    python run\make_drivaer_split.py --ds datasets\drivaer_ds --splits datasets\drivaer_splits
"""
import argparse
import csv
from pathlib import Path


def read_ids(fp):
    return [ln.strip() for ln in open(fp, encoding="utf-8") if ln.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ds", default="datasets/drivaer_ds", help="папка с manifest.csv")
    p.add_argument("--splits", default="datasets/drivaer_splits",
                   help="папка с {train,val,test}_design_ids.txt (из репо DrivAerNet)")
    p.add_argument("--out", default=None, help="куда писать train/val/test.txt (по умолч. = --ds)")
    args = p.parse_args()

    ds = Path(args.ds)
    out = Path(args.out or args.ds)
    out.mkdir(parents=True, exist_ok=True)

    d2r = {}
    with open(ds / "manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d2r[row["design"]] = int(row["run"])
    print(f"manifest: {len(d2r)} дизайнов -> run-id")

    for name in ("train", "val", "test"):
        ids = read_ids(Path(args.splits) / f"{name}_design_ids.txt")
        runs = sorted(d2r[i] for i in ids if i in d2r)
        miss = [i for i in ids if i not in d2r]
        (out / f"{name}.txt").write_text("\n".join(map(str, runs)) + "\n", encoding="utf-8")
        print(f"  {name}: {len(runs)}/{len(ids)} -> run-id  (нет в manifest: {len(miss)})")
    print(f"-> {out}/{{train,val,test}}.txt")


if __name__ == "__main__":
    main()
