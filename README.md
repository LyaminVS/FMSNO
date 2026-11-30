# FMSNO

Flow Matching Surface Neural Operator for learning physical fields on irregular
surfaces. A shared velocity network maps surface points towards the unit sphere.
Geometric features are resampled onto a regular spherical grid, processed by a
neural operator, and interpolated back to the surface.

```text
Surface coordinates and normals
  → learned ODE flow
  → projection onto the sphere
  → bilinear splatting onto a latitude–longitude grid
  → FNO or SFNO
  → interpolation to the input surface
```

The code supports surface-pressure and scalar drag-coefficient prediction, with
data preparation utilities for ShapeNet-Car, AhmedML, and DrivAerNet++.
The mapping is shared across geometries within a training dataset. Optimal
transport provides pretraining targets; it is not required during inference.

## Installation

Use Python 3.10 or newer. A CUDA-enabled PyTorch installation is recommended for
training. Run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The development environment uses this NeuralOperator revision:

```bash
python -m pip install "git+https://github.com/neuraloperator/neuraloperator.git@ae8ef4ea71ffb50102a2c6cc0558edada340b9e5"
```

The optional SFNO backend also requires `torch-harmonics`. The existing training
environment uses version `0.6.5` with PyTorch `2.3.1`:

```bash
python -m pip install --no-deps torch-harmonics==0.6.5
```

## Data

Datasets, precomputed OT correspondences, and trained weights are not bundled.
Obtain datasets separately from their providers.

Pressure training reads one NumPy archive per geometry:

```text
datasets/surface_pressure/
  run_1.npz
  run_2.npz
  ...
  train_ids.txt
  val_ids.txt
  test_ids.txt
```

| Key | Shape | Description |
| --- | --- | --- |
| `points` | `(N, 3)` | Surface coordinates |
| `normals` | `(N, 3)` | Surface normals in the same point order |
| `pmean` | `(N,)` | Surface-pressure targets |

Split files contain one integer geometry ID per line. Supply `--split-dir` to
use fixed splits. Coordinates are centred and scaled per geometry.
`--target-norm global` computes pressure statistics from the training split and
reuses them for validation and inference.

| Dataset | Preparation entry point |
| --- | --- |
| AhmedML boundary files | `python -m run.downsample_boundaries --help` |
| ShapeNet-Car meshes and pressure arrays | `python -m run.preprocess_shapenet --help` |
| DrivAerNet++ geometry and targets | `python -m run.preprocess_drivaer --help` |

## Flow-matching pretraining

Pretraining requires spherical OT caches aligned with the prepared surface
points. Each `run_<id>_otsph.npz` contains `ind_dec`, an integer array of length
`N`, and `n_sqrt`, the spherical grid side length. The indices refer to
`sphere_grid_np` in `run/train_fm_warmup.py`. Point order and coordinate
normalisation must match the corresponding `run_<id>.npz`.

The spherical OT cache generator is not included in this source snapshot.
Given prepared caches, train the velocity network with:

```bash
python -m run.train_fm_warmup \
  --dataset-root datasets/surface_pressure \
  --otsph-dir datasets/surface_otsph \
  --split-dir datasets/surface_pressure \
  --epochs 200 --points-per-mesh 4096 \
  --seed 42 --device cuda --log-dir logs/fm
```

This fits velocities along straight paths between surface points and their OT
targets and saves `logs/fm/checkpoint_last.pt`.

## Joint pressure training

Initialise the mapping from its pretrained checkpoint, then optimise it together
with the operator using pressure, sphere, and uniformity losses:

```bash
python -m run.train_fm_full \
  --fm-ckpt logs/fm/checkpoint_last.pt \
  --dataset-root datasets/surface_pressure \
  --split-dir datasets/surface_pressure \
  --field pmean --target-norm global \
  --operator fno --latent-encoder projector --latent-geometry sphere \
  --expand-factor 3 \
  --fno-hidden 120 --fno-modes 32 32 --fno-layers 4 \
  --factorization tucker --rank 0.4 --domain-padding 0.125 \
  --ode-solver rk4 --ode-steps 8 --cnf-grad-points 10000 \
  --w-sphere-joint 3 --w-unif 1 --unif-kernel gaussian \
  --data-loss rel_l2 --cnf-lr-scale 0.1 \
  --lr 1e-3 --weight-decay 1e-4 --grad-clip 1 \
  --scheduler cosine --epochs 100 --warmup-epochs 0 \
  --seed 42 --device cuda --log-dir logs/pressure
```

This is an example configuration; adjust paths and model size for your
experiment. `--cnf-grad-points` limits the number of points whose mapping retains
a backward graph. The forward pass still uses all input points.

For training without OT pretraining, use `python -m run.train` with the same
joint training arguments, omit `--fm-ckpt`, and set `--warmup-epochs 50` and
`--warmup-points 10000`. This first trains the mapping on geometric losses.

Use `--operator sfno` to select spherical harmonics instead of the 2D FFT.
The SFNO implementation uses dense spectral weights and disables domain padding.

## Evaluation and inference

Evaluate a pressure checkpoint on `test_ids.txt`:

```bash
python -m run.eval_field_test \
  --checkpoint logs/pressure/checkpoint_best.pt \
  --dataset-root datasets/surface_pressure \
  --split-dir datasets/surface_pressure --device cuda
```

Export predictions, mapping trajectories, and visualisations for one geometry:

```bash
python -m run.infer \
  --checkpoint logs/pressure/checkpoint_best.pt \
  --dataset-root datasets/surface_pressure \
  --run 1 --device cuda --out-dir outputs/geometry_1
```

Replace `1` with the desired geometry ID. This diagnostic entry point also reads
reference pressure to compute errors. The model itself takes coordinates and
normals as inputs. No OT cache is needed for inference.

## Drag prediction

`run/train_nf_cd.py` trains the scalar drag predictor from geometry and `cd`
targets. `run/train_nf_cd_fm.py` adds initialisation from an FM checkpoint via
`--fm-ckpt`. Both use the shared surface mapping and operator implementation.
See `utils/drivaer_cd.py` for the data format and
`python -m run.train_nf_cd --help` for training options.

## Code layout

| Path | Purpose |
| --- | --- |
| `models/continuous_nf.py` | Velocity network and ODE integration |
| `models/sphere_proj_flow.py` | Projection, splatting, operator, and interpolation |
| `models/endpoint_mlp.py` | Direct endpoint-MLP alternative |
| `losses/` | Data and geometric losses |
| `config/config.py` | Shared training configuration |
| `run/nf_common.py` | Model construction and shared training components |
| `run/train_fm_warmup.py` | Mapping pretraining from OT correspondences |
| `run/train.py`, `run/train_fm_full.py` | Surface-field training |
| `run/train_nf_cd.py`, `run/train_nf_cd_fm.py` | Drag-coefficient training |
| `utils/` | Dataset loading, normalisation, and preprocessing |
| `visualization/` | Surface and flow visualisation |

Training saves configuration files, checkpoints, and TensorBoard logs under
`--log-dir`. Saved training configurations can be reused with `--config`;
explicit command-line arguments override their values.

The implementation builds on PyTorch, torchdiffeq, and NeuralOperator.
SFNO uses torch-harmonics; mesh processing uses PyVista and Open3D.

## License

This project is licensed under the [MIT License](LICENSE).
Third-party dependencies and datasets retain their respective licenses.
