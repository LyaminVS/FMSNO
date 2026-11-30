"""
Конвертер HCP-кора (GIFTI surface + CIFTI dscalar) -> NF surface-формат run_{N}.npz.

Один run = ОДНО полушарие одного субъекта: кора genus-0, у каждого полушария своя
латентная сфера, поэтому L и R идут отдельными образцами.

Ключи npz (ровно то, что читает AhmedMLSurfaceDataset -> points/normals/pmean):
* points  : (M, 3)  вершины midthickness (анатомия субъекта, вход карты);
* normals : (M, 3)  вершинные нормали (area-weighted, из треугольников);
* pmean   : (M,)    целевое поле из dscalar (миелин/толщина);
* sphere  : (M, 3)  координаты MSM-сферы (для fixed-map бейзлайна, аналог GSNO/OTNO);
* subject : str, hemi : str  (метаданные).

Медиальная стена: CIFTI dscalar покрывает ~29.7k из 32492 вершин. Значения
раскладываются по индекс-карте BrainModel, вершины вне карты (нет данных)
выкидываются согласованно из ВСЕХ массивов -> остаётся связный корковый лист.

Нормали считаются на ПОЛНОМ меше (правильная связность), затем берётся подмножество
валидных вершин.

Запуск (на ЗХОРЕС, в контейнере с nibabel):
    python -m run.preprocess_hcp \
        --src /gpfs/gpfs0/vasilii.liamin/nf/hcp_surf \
        --out datasets/hcp_myelin --field MyelinMap --hemis L R
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import nibabel as nib

HEMI_STRUCT = {
    "L": "CIFTI_STRUCTURE_CORTEX_LEFT",
    "R": "CIFTI_STRUCTURE_CORTEX_RIGHT",
}


def load_surface(path: Path):
    """GIFTI surf.gii -> (verts (V,3) float64, faces (F,3) int64)."""
    g = nib.load(str(path))
    verts = np.asarray(g.agg_data("NIFTI_INTENT_POINTSET"), dtype=np.float64)
    faces = np.asarray(g.agg_data("NIFTI_INTENT_TRIANGLE"), dtype=np.int64)
    return verts, faces


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted вершинные нормали (аккумуляция нормалей граней по вершинам)."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)          # ~2*area * unit-normal грани
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return (vn / ln).astype(np.float32)


def load_cifti_hemi(path: Path, hemi: str):
    """CIFTI dscalar -> (full (V,) float32 с NaN на медиальной стене, vtx индексы данных)."""
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32))[0]   # (grayordinates,)
    bm = img.header.get_axis(1)                             # BrainModelAxis
    struct = HEMI_STRUCT[hemi]
    for name, sl, model in bm.iter_structures():
        if name == struct:
            n_full = int(bm.nvertices[struct])             # 32492
            vtx = np.asarray(model.vertex, dtype=np.int64)  # индексы валидных вершин
            full = np.full(n_full, np.nan, dtype=np.float32)
            full[vtx] = data[sl]
            return full, vtx
    raise KeyError(f"{struct} not found in {path.name}")


def build_hemi_sample(subj_dir: Path, subj: str, hemi: str, field: str):
    """Собрать один образец (полушарие). Возвращает dict массивов или None при нехватке файлов."""
    mid = subj_dir / f"{subj}.{hemi}.midthickness.32k_fs_LR.surf.gii"
    sph = subj_dir / f"{subj}.{hemi}.sphere.32k_fs_LR.surf.gii"
    dsc = subj_dir / f"{subj}.{field}.32k_fs_LR.dscalar.nii"
    if not (mid.exists() and sph.exists() and dsc.exists()):
        return None

    verts, faces = load_surface(mid)
    normals = vertex_normals(verts, faces)          # на полном меше
    sverts, _ = load_surface(sph)
    field_full, _vtx = load_cifti_hemi(dsc, hemi)   # (V,), NaN на медиальной стене

    if verts.shape[0] != field_full.shape[0]:
        raise ValueError(
            f"{subj}.{hemi}: surf V={verts.shape[0]} != cifti V={field_full.shape[0]}"
        )

    keep = np.isfinite(field_full)                  # выкидываем медиальную стену
    return {
        "points": verts[keep].astype(np.float32),
        "normals": normals[keep],
        "pmean": field_full[keep].astype(np.float32),
        "sphere": sverts[keep].astype(np.float32),
        "subject": subj,
        "hemi": hemi,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="корень hcp_surf/{subject}/*.gii")
    ap.add_argument("--out", required=True, help="выходная папка datasets/hcp_*")
    ap.add_argument("--field", default="MyelinMap",
                    choices=["MyelinMap", "thickness", "corrThickness"],
                    help="целевое поле (имя dscalar)")
    ap.add_argument("--hemis", nargs="+", default=["L", "R"], choices=["L", "R"])
    ap.add_argument("--limit", type=int, default=None, help="только первые N субъектов (тест)")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    subjects = sorted(p.name for p in src.iterdir() if p.is_dir())
    if args.limit:
        subjects = subjects[: args.limit]

    manifest = []
    run_id = 0
    skipped = 0
    for subj in subjects:
        subj_dir = src / subj
        for hemi in args.hemis:
            try:
                s = build_hemi_sample(subj_dir, subj, hemi, args.field)
            except Exception as e:  # noqa: BLE001
                print(f"[ERR] {subj}.{hemi}: {e}")
                skipped += 1
                continue
            if s is None:
                skipped += 1
                continue
            np.savez(
                out / f"run_{run_id}.npz",
                points=s["points"], normals=s["normals"], pmean=s["pmean"],
                sphere=s["sphere"], subject=s["subject"], hemi=s["hemi"],
            )
            manifest.append((run_id, subj, hemi, s["points"].shape[0]))
            run_id += 1
        if run_id and run_id % 100 == 0:
            print(f"[{run_id}] runs written | last {subj}")

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "subject", "hemi", "n_points"])
        w.writerows(manifest)

    npts = [m[3] for m in manifest]
    print(f"DONE runs={run_id} skipped={skipped} field={args.field} "
          f"n_points min/med/max={min(npts) if npts else 0}/"
          f"{int(np.median(npts)) if npts else 0}/{max(npts) if npts else 0}")


if __name__ == "__main__":
    main()
