import os
import sys
import glob

import numpy as np

out = sys.argv[1]
fs = sorted(glob.glob(os.path.join(out, "run_*.npz")))
print("nfiles", len(fs))
for f in fs[:8]:
    d = np.load(f, allow_pickle=True)
    print(
        os.path.basename(f),
        "pts", d["points"].shape,
        "nrm", d["normals"].shape,
        "field", d["pmean"].shape,
        "sph", d["sphere"].shape,
        "finite", bool(np.isfinite(d["pmean"]).all()),
        str(d["subject"]), str(d["hemi"]),
        "fmean", round(float(d["pmean"].mean()), 3),
        "fstd", round(float(d["pmean"].std()), 3),
        "nrm_len", round(float(np.linalg.norm(d["normals"], axis=1).mean()), 3),
        "bbox", np.round(d["points"].max(0) - d["points"].min(0), 1).tolist(),
    )
