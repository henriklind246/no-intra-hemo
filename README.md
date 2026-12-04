# no-intra-hemo

Neural operators for intracranial aneurysm hemodynamics on the
[AneuG-Flow](https://huggingface.co/datasets/whding123/AneuG-Flow) transient dataset.

This repository holds the preprocessing infrastructure, which converts the
raw `blood_data.pt` archives on MSI into a compact, memory-mappable layout
that separates static geometry from the time-dependent solution and computes
per-point geometry features from the wall mesh, and the training code with a
pointwise MLP baseline.

## Processed layout

The raw download is never modified. Output goes to a sibling directory:

```
aneug_flow/
├── transient_data/            raw, as downloaded
│   └── stable_0/blood_data.pt, flowsplit_ratio.txt, inlet_centroids.csv, ...
└── processed_data/
    ├── stable_0/
    │   ├── coordinates.npy    (N, 3)     float32   x, y, z
    │   ├── solution.npy       (T, N, 4)  float32   x/y/z velocity, absolute pressure
    │   ├── metadata.json
    │   ├── geometry_features.npy  (N, 5)  float32   from `aneug features`, see below
    │   ├── wall_projection.npz    closest wall triangle + barycentric weights per point
    │   ├── wall/                  wall_mesh.npz + copies of the raw wall files
    │   └── geometry.json          feature channels, checks, statistics
    ├── index.csv              one row per processed case (from `aneug index`)
    ├── raw_manifest.csv       inventory of the raw cases (from `aneug scan`)
    ├── _failures/<case>.json  error + traceback for cases that failed
    ├── _failures/features/    the same for `aneug features`
    ├── _jobs/                 frozen case lists of submitted array jobs
    ├── splits/<name>.json     train/val/test case ids + training statistics (`aneug split`)
    ├── splits/<name>.normalization.json   operator normalization constants (`aneug normalization`)
    └── outlets.csv            measured outlet flow fractions vs flowsplit_ratio.txt (`aneug outlets`)
```

`metadata.json` records the case id, N and T, the flow split exactly as stored
in `flowsplit_ratio.txt` (file order, not yet mapped to outlets), the raw
`inlet_centroids.csv` text, per-channel and per-snapshot statistics, the
coordinate bounding box, verification results, source file sizes and the git
commit that produced it.

Design choices, from the storage plan:

- **Geometry is static, the solution is dynamic.** Coordinates are stored once.
  Conversion fails if any snapshot's coordinates differ from snapshot 0, since
  that would mean a different point order and misaligned fields.
- **Time-major solution** so `solution[t]` and `solution[t, idx]` read one
  snapshot (or a point subset) from disk without loading the trajectory.
- **float32 at full resolution, no normalization.** Per-case statistics are
  stored so normalization constants for any train split can be pooled exactly
  later (`pooled_solution_stats`) without re-reading the data.
- **Raw geometric inputs only.** Learned geometry memory is computed during
  training. `geometry_features.npy` (wall distance etc.) will be a separate
  stage, so feature ablations never rewrite the solution files.
- **Safe to rerun.** Each case is written to a temporary directory, compared
  value-for-value against the source, and only then renamed into place.
  Completed cases are skipped, so a resubmitted job only does what is missing.

Not decided yet, and therefore not done: snapshot physical times
(`snapshot_times` is `null`), which outlet each flow-split value belongs to,
and spatial sampling. Coordinates are in metres (`coordinate_units_verified`
is still `false` in metadata.json, but the inspect report confirmed it: the
OBJ surfaces, in mm, are exactly 1000 times larger in the same frame). The
`inlet_centroids_raw` metadata field is only a 4 KB text preview of a file
that actually lists the inlet cap's triangle vertices; use `wall/` instead.

## Geometry features

`aneug features` writes `geometry_features.npy`, shape (N, 5) float32 in
metres, one row per volume point, in this channel order:

| channel | meaning |
| --- | --- |
| `wall_distance` | Euclidean distance to the vessel wall (exact distance to the closest point on the wall triangle mesh) |
| `geodesic_inlet` | geodesic distance through the fluid from the inlet cross-section (the cap of the node-type-2 rim) |
| `geodesic_outlet3` | the same from the outlet cap of node type 3 |
| `geodesic_outlet4` | the same from the outlet cap of node type 4 |
| `geodesic_aneurysm` | the same from the aneurysm sac wall (node type 1) |

Model C (coordinates, time, wall distance, inlet and two outlet distances)
uses the first four; the aneurysm distance is extra.

- **Wall mesh.** `wall_mesh_registration.pt`: 35k nodes and 71k triangles for
  stable_0, in the same frame as the volume points. Node types, as identified
  on stable_0: 0 wall, 1 aneurysm sac, 2 inlet rim, 3 and 4 outlet rims.
- **Volume geodesics.** The volume points have no stored connectivity.
  1. Each point is joined to its 32 nearest neighbours.
  2. Edges that leave the fluid are dropped: an edge goes if it crosses a
     wall triangle or its midpoint lies outside the wall. Paths therefore
     cannot jump between vessels that nearly touch.
  3. Dijkstra runs from each source:
     - inlet and outlets: every point on the cap plane fitted to that open
       rim of the wall mesh, so the whole cross-section starts at about 0;
     - aneurysm: every point whose closest wall is the sac, starting from its
       wall distance.
- **Accuracy and cost.** On a synthetic 885k-point tube with boundary-layer
  point stacks, graph paths came out 0.6% longer than the true distance at
  the median (2.5% at the 95th percentile). The case took about 70 s and
  3 GB.
- **The dataset's own geodesics are only used for checks.** They are surface
  distances divided by a per-case maximum, which loses the length scale.
  Surface geodesics recomputed in metres on the wall mesh must line up with
  them, which confirms the node-type labels.
- **Checks on every case,** recorded in `geometry.json`. A case fails if:
  - the registration and graph files disagree;
  - a node type is missing;
  - the wall and volume frames differ;
  - `inlet_centroids.csv` is not closest to the type-2 nodes.

  A case also fails if no volume points lie on a cap, or if more than 0.1% of
  the points are cut off from a source. Fewer cut-off points take their
  nearest connected neighbour's value. Nearly every case has two or three
  of them; their count is in `checks.geodesic_sources` and they only give a
  warning above 0.001% of the points.

  It gets a warning if:
  - the recomputed surface geodesics don't line up with the dataset's
    normalized ones (correlation below 0.99, or the expected type-2/3/4
    column order doesn't fit);
  - the flow split differs between files;
  - the wall triangles aren't consistently wound, or a cap needed a fallback.

  On the full dataset the only warning left is in 26 cases, where the sac
  geodesic correlates about 0.98 with the dataset's aneurysm distance. Both
  of its fields (`global_geo_dist` and the registration `geo_dist`) give the
  same number, so the dataset probably measures from a slightly different
  set of sac nodes. The labels still match, and the feature is our own.
- **For later.**
  - `geometry.json` records each boundary's size (`checks.boundaries`), for
    matching flow-split values to outlets.
  - `wall_projection.npz` and `ProcessedCase.wall_to_volume` carry any
    per-wall-node field into the volume without the raw files, for example
    the fluid-facing normals stored in `wall/wall_mesh.npz`, Laplacian
    eigenvectors, or wall shear.

## Directional features

`aneug directions` ([src/data/directions.py](src/data/directions.py)) adds
where the vessel points and how wide it is, which the distances alone don't
say. It reads only processed files (coordinates, geometry features,
`wall_projection.npz`, `wall/wall_mesh.npz`, `geometry.json`), so it works
after the raw purge and for any new geometry that has been through
`aneug features`; nothing comes from the CFD solution or from finding the
aneurysm neck. Output: `directional_features.npy` (N, 7) float32 and
`directional.json` (written last; marks the stage complete).

| input | per | meaning |
| --- | --- | --- |
| `wall_normal_x/y/z` | point | gradient of the wall distance: unit vector from the closest wall point to the point (on the wall: the interpolated wall normal). Flips across the vessel's centre line |
| `inlet_direction_x/y/z` | point | gradient of `geodesic_inlet`: the local direction away from the inlet through the fluid. Least-squares fit over the point's edges in the fluid graph the geodesics use, averaged over neighbours twice. Length about 1, shorter where distance fronts meet (inside the sac) |
| `inlet_normal_x/y/z` | case | the inlet cap's normal, pointing into the fluid (the inflow direction); stored in `directional.json`, given to every point |
| `local_diameter` | point | diameter of the largest wall-free ball containing the point: the vessel diameter in a vessel, the sac's size in the sac, in metres |

On a synthetic tube the wall normal matches the inward radial direction, the
local diameter is within 1-2% of the tube's, and the inlet direction is
within a few degrees of the axis (graph distances through a point cloud
zig-zag a little). About 5 s and 2 GB per 300k-point case.

Local diameter in the boundary layer: the ball centres are thinned, and a
ball moved sideways misses points micrometres from the wall, so a point also
counts as inside a ball within 10% beyond its radius, provided the centre is
on the fluid side of the point's own nearest wall (which keeps the margin
from reaching through a thin wall into another vessel; tested with two tubes
0.05 mm apart). The diameter's neighbour edges are the 16 nearest
neighbours without those behind a point's own wall or between facing walls,
so it needs only the coordinates, the wall distance and the wall normals.
Version 1 of the stage lacked the margin and left 2-4% of the points of real
cases at twice their wall distance; `directional.json` records
`directions_version` 2, and version 1 outputs count as missing.
`aneug directions --diameter-only` recomputes just the diameter in existing
files (the same result as a full recompute, without the fluid graph and the
inlet-direction fit):

```bash
NUM_SHARDS=128 MAX_CONCURRENT=64 scripts/msi/submit_directions.sh "" --diameter-only
```

The model sees them only with a normalization that includes them
(`aneug normalization --directional`, below): 10 more inputs, 18 in all.
The vectors keep scale 1 (dimensionless, so they keep their direction and
rotate like the coordinates under augmentation and `evaluate --rotations`);
the local diameter is divided by its training RMS. `--directional
wall_normal,local_diameter` (a comma list of `wall_normal`,
`inlet_direction`, `inlet_normal`, `local_diameter`) takes a subset.

## Train/validation/test split

`aneug split` splits by geometry: the unit is the case, so all 80 snapshots of
a geometry land in the same part and no snapshot of a test geometry is ever
seen in training. The default is 80/10/10 with seed 0. For the 634 cases
that is 508/63/63 (`splits/default.json`, committed).

- **Which cases.** Every case with a complete conversion and geometry
  features, minus an optional `--exclude-file`. Cases left out are listed
  with the reason.
- **Reproducible.** The assignment depends only on the set of eligible case
  ids and the seed. The file is never overwritten without `--overwrite`.
- **Related geometries.** If some cases share a parent vessel, pass
  `--groups-file` (CSV with `case_id,group`) and each group stays in one part.
- **Training statistics.** The file also stores exact per-channel statistics
  of the solution and the geometry features over the training cases only,
  ready for the normalization constants.

Keep the split in the repository, since scratch is purged:

```bash
mkdir -p splits && cp /scratch.global/$USER/aneug_flow/processed_data/splits/default.json splits/
```

```python
from src.data import Split

split = Split.load("splits/default.json")
train = split.cases(root, "train")       # list of ProcessedCase
val_ids = split.ids("val")
stats = split.train_stats["solution"]    # training-only mean/std/min/max
```

## Operator inputs, normalization and loading

The operator maps, for one geometry, per-point inputs plus two global inputs
to the flow at that time:

| | inputs | shape |
|---|---|---|
| per point | x, y, z, wall_distance, geodesic_inlet, geodesic_outlet3, geodesic_outlet4, geodesic_aneurysm | (N, 8) |
| per point, optional | the 10 directional inputs (see Directional features), with a `--directional` normalization | (N, 18) in all |
| per case | outlet flow split | (2,) |
| per query | prediction time, as a phase of the cycle in [0, 1) | scalar |
| **output** | u, v, w, gauge pressure | (N, 4) |

`Normalization` ([src/data/normalize.py](src/data/normalize.py)) takes its
constants from the split's training cases only:

- **Outputs and distances are scaled, never shifted**, so physical zeros stay
  zero: no-slip at the wall, zero distance on the wall or a cap, zero gauge
  pressure at the reference point.
- **Velocity:** one scale for u, v and w (the RMS component), so vectors keep
  their direction.
- **Pressure:** the target is gauge pressure `p - 101325 Pa`, divided by its
  RMS. The solver pins the pressure at the coordinate origin to the operating
  pressure (the point nearest the origin stays within 15 Pa of 101325 in
  every snapshot), so the offset carries no physics. Report errors also with
  each snapshot's mean removed.
- **Coordinates:** divided by the largest absolute training coordinate, which
  keeps the frame and puts the origin (the pressure reference) at zero.
- **Geometry features:** each divided by its own RMS.
- **Flow split:** each value standardized over the training cases.
- **Time:** snapshot `k` of `T` is phase `k / T`, which assumes evenly spaced
  snapshots over one cycle (the dataset has no physical times).
  `periodic_time_features` gives sin/cos harmonics.

**Flow-split order.** The operator needs the split in outlet order (node
type 3, node type 4), matching the outlet geodesic channels.
`flowsplit_ratio.txt` has no documented order. `aneug outlets` measures the
flow leaving each outlet cap; on the full dataset the measured fractions match
the file within 0.02 (median) and inflow matches outflow within 6%.

- The file is in outlet order for most cases.
- 14 cases are confidently reversed: the measured and file fractions lie on
  opposite sides of 0.5, each at least 0.05 away from it.
- 8 cases have an unreliable measurement and keep the file order.

`aneug normalization` reads the report and stores both lists in the
normalization file. `Normalization.case_flow_split` and the datasets then
reverse the swapped cases, so nothing else needs to know about it.

**Inflow is not a separate input.** The inlet flow differs between cases
(15% spread), but the mean inlet velocity is the same, 0.39 m/s (2.5% spread;
flow and inlet area correlate 0.99), and it peaks at snapshot 12 in every
case. So every case has the same inlet velocity waveform, and the inflow
follows from the geometry.

Two map-style datasets ([src/data/dataset.py](src/data/dataset.py)) read only
what they need from the memory maps and work with a PyTorch `DataLoader`:

- `SampledPoints` for training: item `i` is one (case, snapshot) pair with a
  fresh random subset of `points` points; an epoch visits every pair once.
  `snapshots=s` adds s - 1 other snapshots at the same points. Call
  `set_epoch(e)` each epoch for new points.
- `FullField` for evaluation: every point of every snapshot, in contiguous
  chunks; use `batch_size=None`.

```python
from torch.utils.data import DataLoader
from src.data import FullField, Normalization, SampledPoints, Split

root = "/scratch.global/lind1775/aneug_flow/processed_data"
split = Split.load("splits/default.json")
norm = Normalization.load("splits/default.normalization.json")
train = SampledPoints(split, "train", root, norm, points=16384)
loader = DataLoader(train, batch_size=8, shuffle=True, num_workers=4)
for epoch in range(epochs):
    train.set_epoch(epoch)
    for b in loader:
        # b["inputs"] (B, K, 8), b["flow_split"] (B, 2), b["time"] (B, 1), b["targets"] (B, 1, K, 4)
        ...
val = FullField(split, "val", root, norm, chunk=65536)
for c in DataLoader(val, batch_size=None):
    pred_si = norm.physical(model(c).numpy())   # m/s and gauge Pa
```

## Training

`python -m src.train` trains, resumes and evaluates runs
([src/train/](src/train)); the models are in [src/models/](src/models).

**Baseline: pointwise MLP** ([src/models/mlp.py](src/models/mlp.py)). Every
point is predicted on its own from its 8 point inputs, the flow split and
sin/cos harmonics of the phase (4 by default), so all it knows about the
geometry comes from the distance features. Default: width 256, depth 6,
GELU, about 335k parameters.

**Time-conditioned LinearNO** ([src/models/linearno.py](src/models/linearno.py),
[configs/linearno.json](configs/linearno.json)). The chunk-capable LinearNO
from the AhmedML benchmark at its efficient size (8 blocks, width 256,
8 heads, MLP ratio 2, key ratio 1). Every point attends to a softmax-weighted
average over all points of its field, in time linear in the number of points.
Added for AneuG-Flow:

- **Time and flow-split conditioning:** sin/cos harmonics of the phase and
  the flow split give a condition vector that scales, shifts and gates every
  block's LayerNorms and residual branches (adaptive LayerNorm). One
  modulation layer is shared by all blocks, with a small per-block table, to
  keep the model small.
- **Early geometry memory injection (FiLM):** following Xia and
  Aviles-Rivero, "Do Neural Operators Forget Geometry?" (ICML 2026). A
  shared pointwise MLP on the original point inputs gives per-point gamma
  and beta, and after each of the first half of the blocks (0-3 of 8) the
  hidden state becomes `gamma * x + beta`. Injecting only early avoids the
  "geometric shortcut" the paper finds with late injection. The geometry
  encoder does not depend on time. `--injection-blocks n` changes how many
  blocks, `--no-geometry-injection` turns it off (the plain LinearNO, for
  comparison).

Both start as identities (zero-initialized modulation, gamma = 1, beta = 0),
so the untrained model is exactly the original LinearNO. 4.6M parameters
(3.85M of them the AhmedML backbone, 0.6M conditioning, 0.13M geometry
encoder).
Training attends over the sampled points of each item; evaluation attends
over every point of the field, accumulated chunk by chunk, which gives the
same result as one pass over all points.

Every model follows the same interface,
`forward(inputs (B, K, 8), flow_split (B, 2), time (B, s)) -> (B, s, K, 4)`,
so others can be added to `src.models` and trained with the same loop
(pair models, below, also take a source field and its time).

**Training.** A step is `batch_size` (case, snapshot) items of `points`
random points each, from `SampledPoints` with an `EpochSampler`: 8 x 32768
for the MLP, 4 x 65536 for LinearNO (more points per item give its attention
a better estimate of the field). The loss is the MSE of the normalized
outputs (`--loss huber` is less sensitive to the few cases with extreme
pressure drops). bfloat16 autocast on GPUs.

| | MLP baseline | LinearNO |
|---|---|---|
| optimizer | AdamW, betas (0.9, 0.999), weight decay 1e-4 | the same |
| schedule | linear warmup (1000 steps) to 1e-3, cosine to 1e-5 | OneCycleLR, max 5e-4, 5% warmup, cosine annealing, no momentum cycling |
| gradient clipping | 1.0 | 1.0 |
| steps | 50000 | 50000 |

OneCycleLR has a fixed length, so a LinearNO run can be resumed but not
extended.

**Rotation and reflection augmentation** (`--augment rotation` or
`--augment rotation_reflection`, [src/train/symmetry.py](src/train/symmetry.py)).
The flow equations do not depend on the orientation: for an orthogonal
matrix R about the origin, the rotated (or mirrored) geometry has the
rotated flow, `u'(Rx) = R u(x)`, and the same pressure. The wall and
geodesic distances, the flow split (the outlets keep their identities) and
the time stay the same, and so does the origin, where the solver pins the
pressure. Each training item gets its own random R, applied to its
coordinates and velocity; coordinates and velocity components each share
one normalization scale, so R applies to the normalized values directly.
Rotations are uniform over all orientations by default, or limited to
`--augment-max-angle` degrees about a random axis; `rotation_reflection`
also mirrors half the items. The matrices depend only on (seed, step), so a
resumed run sees the same ones. Validation and `best.pt` stay in the
original orientation, as for runs without augmentation. Augmentation
refuses geometry channels it does not know to be scalars: a vector channel
(a gradient or a normal) would have to rotate too.

**Canonical orientation** (`aneug normalization --canonical`,
[src/data/canonical.py](src/data/canonical.py)). Instead of teaching the
model to ignore orientation, every case is rotated about the origin into
its own frame before normalizing: z along the inlet normal (into the fluid),
x along a reference direction made perpendicular to z, y = z cross x (a
proper rotation). Coordinates, velocity targets and vector inputs rotate;
pressure, distances and scalars do not. The reference direction is one of
three rules, the same for every case so the frame means the same thing
across the dataset:

| rule | direction |
|---|---|
| `sac` | inlet centroid -> sac centroid |
| `outlets` | outlet 4 centroid -> outlet 3 centroid (how the bifurcation lies) |
| `outlet3` | inlet centroid -> outlet 3 centroid |

A direction closer than 15 degrees to the inlet axis is ill-conditioned
(its perpendicular part is small, so small shape differences would swing
x). The command picks the rule that is well-conditioned for the most
training cases, logs each rule's angle statistics, stores the choice as
`canonical_axis`, and lists the cases where it is not (they fall back to the
other rules, then a coordinate axis). The coordinate scale becomes the
largest distance from the origin, so rotated coordinates stay in [-1, 1].
It needs the directional stage (for the oriented inlet normal) but not the
directional inputs: `--canonical` alone gives the plain 8 inputs, and
`--canonical --directional` both. Relative L2 errors are the same in either
frame, so evaluation is unchanged; `analyze` turns predictions back into each
case's frame. Tested with an exactly rotated copy of a case: the same inputs
and targets in the canonical frame, and a trained model's predictions for the
copy are the rotation of those for the original.

```bash
scripts/msi/run.sh normalization --split splits/default.json --canonical
```

```bash
scripts/msi/submit_train.sh train --config configs/linearno.json --name linearno_canon --normalization splits/default.canonical.normalization.json
```

**I/O.** Each item reads a whole snapshot slab (~8 MB), however few points it
keeps, so an epoch (508 cases x 80 snapshots) reads about 325 GB. The log
line reports `data wait`: when it is high, raise `points` (nearly free) or
`num_workers` rather than `batch_size`.

**Validation** runs every `eval_every` steps on full fields of all validation
cases at snapshots 2, 12 (peak inflow), 22, ..., 72. Metrics
([src/train/metrics.py](src/train/metrics.py)), per (case, snapshot):

| metric | |
|---|---|
| `velocity_rel_l2` | relative L2 error of the velocity vectors |
| `pressure_rel_l2` | the same for gauge pressure |
| `pressure_centered_rel_l2` | the same with each field's mean pressure removed |
| `velocity_mae`, `pressure_mae`, `pressure_centered_rmse` | in m/s and Pa |
| `score` | mean of the velocity and centered pressure errors; picks `best.pt` |
| `sac_velocity_rel_l2`, `sac_pressure_centered_rel_l2`, `sac_velocity_mae`, ... | the same over the aneurysm sac's points only, relative to the sac's own flow |
| `sac_point_fraction` | share of the field's points in the sac |
| `sac_velocity_error_share` | share of the field's squared velocity error in the sac |

All points weigh the same (the mesh is finer near the wall, so this is not a
volume average).

**The sac region** (`ProcessedCase.sac_mask`) is every point whose closest wall
point is on the aneurysm sac (wall node type 1), the same points the
`geodesic_aneurysm` feature starts from. It needs only the processed files.
It covers the sac interior and the few parent-vessel points at the neck that
are closer to the sac wall than to any other wall. Flow in the sac is slower,
so its relative errors come out larger than the field's; compare
`sac_velocity_mae` (m/s) with `velocity_mae` too, and `sac_velocity_error_share`
with `sac_point_fraction` to see whether the error is concentrated in the sac.
The summary also lists the cases with the largest sac velocity error
(`worst_sac_cases`).

Training and validation metrics on the same checkpoint tell underfitting
from poor generalization, in the sac as well as overall. Every 4th snapshot
includes peak inflow (snapshot 12), and 63 training cases match the size of
the validation set:

```bash
scripts/msi/submit_train.sh evaluate runs/linearno --part val --snapshot-stride 4
```

```bash
scripts/msi/submit_train.sh evaluate runs/linearno --part train --max-cases 63 --snapshot-stride 4
```

**Orientation dependence.** `evaluate --rotations n [--reflections]
[--max-angle a] [--rotation-seed s]` also predicts every field under n random
orthogonal matrices (the same n for every field) and turns the predicted
velocity back into the original frame. It reports:

- `original`: the usual metrics in the original orientation;
- `transformed_mean`: the same metrics on the transformed fields, averaged
  over the n matrices (an orientation-independent model scores the same);
- `equivariance`: per field and matrix, `||R^T u(Rx) - u(x)|| / ||u(x)||` of the
  predicted velocity, and the same for the predicted gauge pressure; 0 for a
  model that ignores the orientation. bfloat16 rounding alone gives a small
  floor;
- `per_transform`: each matrix with its angle, determinant and metrics.

The results go to `eval_<part>_<checkpoint>_rot<n>[r].json/.csv` (`r` with
reflections), next to the plain evaluation, which they do not overwrite. A
field costs n + 1 predictions, so use fewer cases or snapshots:

```bash
scripts/msi/submit_train.sh evaluate runs/linearno --part val --max-cases 15 --snapshot-stride 10 --rotations 4 --reflections
```

**Diagnostics** (`analyze`, [src/train/analysis.py](src/train/analysis.py)).
For one or two runs (the first picks the cases) and about 15 validation
cases, every case is predicted at evenly spaced snapshots over the whole
cycle (every 2nd by default) and the error is taken apart. Each split points
to a different fix:

| file | what | points to |
|---|---|---|
| `frequency.csv` | the error over the cycle in temporal Fourier components: time mean (k = 0) and harmonics k = 1, 2, ... (shares add up to 1), by sac / vessel / all | mostly k = 0: geometry -> flow structure; mostly k >= 1: the time formulation |
| `harmonics.csv` | the CFD's own content: time-varying share of the energy, share in the first k harmonics, and two model-free references: the true time mean, or the previous snapshot, used as the prediction | how many harmonics a Fourier-in-time output would need; how hard the time dependence is |
| `regions.csv` | error by wall distance, local diameter, sac / vessel: relative L2 and share of points and of error | near-wall (locality, later WSS) vs. core |
| `smoothness.csv` | at peak inflow and diastole, predicted / CFD RMS vorticity and velocity-gradient magnitude, and the vorticity error, from one least-squares gradient on one neighbour graph | below 1: over-smoothed (a local operator); about 1 with large errors: structures in the wrong place (global) |
| `descriptors.csv`, `descriptor_correlations.json` | every training and validation case's sac size, inlet and outlet diameters, size ratio, sac share of the wall, inlet angle, flow split, distance to its nearest training case; Spearman correlations with each run's per-case errors | which geometries are hard; whether hard means unlike the training set (data-limited) |
| `slices/<case>.npz` | speed and error on the plane through sac, inlet and outlet 3, peak inflow and time mean, CFD and each run | what the error looks like |
| `summary.json` | all of it pooled over the cases | |

Cases: by default the 3 hardest by sac velocity error, with two runs the 3
where they differ most, and the rest spread over the ranking (from the
first run's `eval_val_best.csv`, so run `evaluate --part val` first), or
`--cases`. Pressure is centered per snapshot. `--descriptors-only` skips the
predictions (CPU, no checkpoint). `plot-analysis DIR` draws
`figures/summary.png` and a slice figure per case (needs matplotlib, e.g.
locally after copying the output directory, which is small).

```bash
scripts/msi/submit_train.sh analyze runs/linearno runs/linearno_dir --out analysis/linearno_vs_dir
```

```bash
python -m src.train plot-analysis analysis/linearno_vs_dir
```

**Wall shear stress** (`wss`, [src/train/wss.py](src/train/wss.py)). The
models never see WSS during training; this derives it from the predicted
velocity and scores it against the solver's WSS with the metrics of the
published WSS surrogates on AneuG-Flow, so the numbers can be put next to
theirs. It needs the solver's WSS copied out of the raw files first
(`aneug wss`, step 8b under *Running on MSI*).

How WSS comes from a velocity field: at every wall mesh node a weighted
least-squares fit over the 32 nearest volume points (no-slip: zero on the
wall, with tangential quadratic terms for the wall's curvature) gives
du/dn; WSS = mu(shear rate) times its tangential part, with the CFD's
Carreau viscosity law ([src/data/wss.py](src/data/wss.py); `--newtonian MU`
for a constant). The fit is linear in the velocity, so it is a fixed
stencil per case. On a tube with a boundary-layer point cloud it is exact
for Poiseuille flow and within 0.4% for a blunter (1 - r^4) profile; on
the real meshes the floor below measures it. Three comparisons per case:

| comparison | what it measures |
|---|---|
| `<run> vs solver` | the number to compare with the literature |
| `cfd_velocity vs solver` | the floor: the same post-processing on the CFD's own velocity. The model can't do better than this |
| `<run> vs cfd_velocity` | the model's own error, with the post-processing error cancelled |

Metrics over the wall nodes (all, and sac), per snapshot (every 4th by
default) and then averaged over snapshots, then mean and median over cases: `rel_l2` = ||e(t)|| /
||w(t)|| over all nodes and components (RHSIA's rL2); `rel_l2_peak` = RMS
error / the case's peak nodal |w| over the cycle (the reading of RHSIA's
"max-based" rL2* that fits their rL2/rL2* ratios; `rel_l2_cyclemax` is the
literal one, the cycle's largest ||w(t)||); `magnitude_rel_l2` for |w|
only. Also TAWSS, OSI and RRT per node over the evaluated snapshots, with
`rel_l2` and `rel_l2_peak`. Outputs (default `analysis/wss_<part>_<runs>`):
`snapshots.csv`, `cases.csv`, `stencils.csv` (valid nodes and the solver's
sign convention per case), `summary.json` (with the literature numbers
below).

Published results on AneuG-Flow transient WSS (percent):

| paper | model (training cases) | rL2 | rL2* |
|---|---|---|---|
| RHSIA, [arXiv 2601.19876](https://arxiv.org/abs/2601.19876) | graph transformer T1* (520 + steady augmentation) | 26.98 | 2.84 |
| | graph transformer T1 (520) | 32.51 | 3.45 |
| | graph U-Net U1 (520) | 36.88 | 4.05 |
| | LaB-VATr V1 (720) | 32.13 | 3.87 |
| | LaB-GATr G1 (720) | 38.44 | 4.79 |
| | T1*: TAWSS / OSI / RRT | 13.54 / 68.35 / 17.31 | 3.81 / 5.34 / 2.62 |

Caveats when comparing: those models predict WSS directly with WSS
supervision on 520-720 training cases and a random 9:1 split of 808
pulsatile cases (the split, frame count and rL2* formula are not fully
specified). The operators here are trained only on volume velocity and
pressure (508 training cases, the geometry-grouped split), and their WSS
error also includes the post-processing floor. The AneuG-Flow paper's own
benchmark (4.67% for a "normalized WSS pattern", PointNet / graph U-Net)
is on steady cases and is not comparable.

```bash
scripts/msi/submit_train.sh wss runs/linearno --part val --floor-only
```

```bash
scripts/msi/submit_train.sh wss runs/linearno --part val
```

Both run as the evaluation job (one A100, 30 minutes). Nearly all the time
is predicting full fields: by default every 4th snapshot (20 per cycle),
63 cases x 20 = 1260 fields, about 15 minutes for one run. Run one run per
job; every file is rewritten after each case, so a job that does hit the
limit keeps the cases it finished (`complete` in summary.json).

**Source-target pair formulation** (`pair_linearno`,
[src/models/pair_linearno.py](src/models/pair_linearno.py),
[src/data/pairs.py](src/data/pairs.py),
[configs/pair_linearno.json](configs/pair_linearno.json)). A second
formulation next to the direct one: instead of the field at a time from the
geometry alone, the operator predicts the field at a target snapshot from
the field at a source snapshot of the same case,

    G(geometry, flow split, u_s, p_s, t_s, t_t)(x) -> u_t(x), p_t(x),   u_t = u_s + delta_u, p_t = p_s + delta_p

trained all-to-all on every pair of each training case's snapshots, as in
Poseidon's all2all training (Herde et al., 2024).

- **Pairs** (`--pair-mode`): `forward` (default), every t_t > t_s,
  80 x 79 / 2 = 3160 per case; `all`, every t_t != t_s (6320 per case),
  where a pair with t_t < t_s is the prediction forward across the end of
  the periodic cycle. No identity pairs, since with the residual output they
  only teach the model to output zero. Each training item is one (case,
  source, target) with `points` random points, at the same points in both
  snapshots (`SampledPairs`, an epoch = every pair of every case once).
  `--snapshots-per-item n` gives n targets of the same source per item.
- **Model:** the LinearNO above, with the normalized source field (u, v, w,
  p) added to the lifting MLP's input, and the condition vector built from
  the flow split and harmonics of the target phase, the source phase and
  the lead (t_t - t_s mod 1). The absolute phases stay in, not only the
  lead, because the inflow waveform depends on time: the same lead from
  systole and from diastole are different maps. The FiLM geometry encoder
  sees only the geometry. Residual output (`--no-residual` to predict the
  target directly): the source is added back in float32, so a network that
  outputs zero predicts persistence. 4.60M parameters (LinearNO 4.59M).
  The heat-conduction project (no-tps-ihcp) predicts the target directly,
  with the source only as an input channel: that is `--no-residual` here.
  The two are equally expressive (the network sees the source either way);
  the residual starts from persistence and makes the output the change,
  which helps where the change is small (short leads, slow phases of the
  cycle) and matters little across systole, where the change is as large
  as the field.
- **Validation** (picks best.pt): from source snapshot 0
  (`--pair-eval-sources`, comma-separated) to the usual validation
  snapshots (2, 12, ..., 72), full fields: the same cost as the direct
  model's validation, with the same score.
- **Lead-time curriculum** (optional, `--curriculum-steps N`;
  [configs/pair_linearno_curriculum.json](configs/pair_linearno_curriculum.json)),
  as in the heat-conduction project: the pairs are ranked by lead, and over
  the first N steps, in `--curriculum-stages` (25) equal stages, stage s
  draws only pairs with lead <= (s + 1) / 25 of the largest (79 snapshots):
  leads 1-3 first, then up to 6, 9, ..., and after N steps every pair. All
  cases are in every stage. The heat project grew the lead once per epoch
  over its first 25 of 41 epochs (about half its optimizer steps); here an
  epoch of all pairs is longer than a whole run, so the stages are counted
  in steps, and the config spends half the run (25000 of 50000 steps) in
  the curriculum. `train.log` shows the largest lead drawn (`max lead`).
  Validation always covers every lead. `--curriculum-by cycle_distance`
  ranks by min(lead, 80 - lead) instead: the cycle is periodic, so lead 79
  (0 -> 79) ends one snapshot before the source's phase, which is close to
  it, unlike in heat conduction where a longer lead is always harder.
- **Everything else as for LinearNO:** loss, optimizer, schedule,
  augmentation (the source velocity is rotated with the target's), exact
  resumption (also within the curriculum).

Evaluation of a pair run (`evaluate` picks this from its config):

| | |
|---|---|
| `evaluate runs/pair_linearno --part val` | one step from each source (default: the run's, i.e. snapshot 0) to every `--snapshot-stride`-th snapshot -> `eval_val_best.json/.csv` |
| `--sources 0,20,40,60` | other sources -> `eval_<part>_<ckpt>_src0-20-40-60` |
| `--rollout 5` | autoregressive: from each source, steps of 5 snapshots, each from the previous prediction -> `eval_<part>_<ckpt>_rollout5_src0` |

The CSV has one row per (case, source, target) with `source_snapshot`,
`snapshot` and `lead` (target - source mod 80; for a rollout, since its
true start); the JSON adds `per_lead` and `per_source` means and
`persistence`, the same metrics for predicting each target as its source,
the trivial reference a pair model has to beat (it shows how much of each
target the source alone already explains). `analyze` and `wss` work on pair runs too: every snapshot is
predicted from the CFD field at `--pair-source` (default: the run's first
validation source, 0); that snapshot itself is the given CFD field, so it
is exact (1 of the 20 snapshots of `wss`; choose a source outside the
evaluated snapshots, e.g. `--pair-source 2` for an `all`-mode run, to
avoid it). A `forward`-mode run predicts only snapshots after its source,
so it needs source 0 there.

Comparing with the direct LinearNO: the pair model is given a true field
of the case, so it solves an easier problem. From source 0 to all other
snapshots it is the "known initial state" surrogate; its `per_lead` shows
how the error grows with the lead, and the rollout shows how errors
accumulate. Same targets: `evaluate` both at the same stride (the pair run
leaves out its source snapshot).

```bash
scripts/msi/submit_train.sh train --config configs/pair_linearno.json
```

```bash
scripts/msi/submit_train.sh train --config configs/pair_linearno_curriculum.json
```

```bash
scripts/msi/submit_train.sh evaluate runs/pair_linearno --part val --snapshot-stride 4
```

```bash
EVAL_TIME=01:00:00 scripts/msi/submit_train.sh evaluate runs/pair_linearno --part val --snapshot-stride 4 --sources 0,20,40,60
```

```bash
scripts/msi/submit_train.sh evaluate runs/pair_linearno --part val --rollout 4
```

```bash
scripts/msi/submit_train.sh wss runs/pair_linearno --part val
```

Evaluation time goes with the number of fields, about 0.7 s each on an
A100 (the `wss` timing): from source 0 at stride 4, 63 x 19 = 1197 fields,
about 15 minutes; the four sources above give 63 x 46 = 2898 fields
(forward mode: fewer targets after later sources), hence the hour; the
rollout in steps of 4, 63 x 19 fields. Each pair item reads two snapshots instead of one, so if `train.log` shows
a high data wait, give the job more CPUs and workers (`TRAIN_CPUS=16`,
`--num-workers 12`).

**Streamline figures in ParaView** (`paraview`, `paraview-cases`,
[src/train/paraview.py](src/train/paraview.py)). Writes one case's CFD
field and the predicted fields of one or more runs, at a few snapshots, as
files for ParaView. The rendering itself is done in ParaView. Every field
uses the same points, cells and seeds, so the panels differ only in the
velocity.

1. Choose a case and snapshots. `paraview-cases` ranks every (case,
   snapshot) of two runs' existing `eval_<part>_best.csv` by how much the
   second run lowers the sac velocity error below the first (pair runs:
   rows from their source, default 0). It needs no GPU and runs in seconds
   in an interactive session. It writes
   `analysis/paraview/cases_<part>_<run1>_vs_<run2>.csv` and prints the
   top rows and the rows of any `--case`:

   ```bash
   conda activate tps && python -m src.train paraview-cases runs/linearno runs/pair_linearno --labels baseline,pair --case stable_4361
   ```

2. Export (an evaluation job; the first export of a case also builds its
   mesh, so give it an hour). To check the errors of more snapshots
   first, add `--errors-only`, which skips the mesh and the ParaView
   files:

   ```bash
   EVAL_TIME=01:00:00 scripts/msi/submit_train.sh paraview runs/linearno runs/pair_linearno --case stable_4361 --snapshots 12,16,40 --labels baseline,pair
   ```

3. Check `analysis/paraview/stable_4361/summary.json` before drawing.
   `unseen` must be true (the case is in no run's training part). Then
   compare `errors.csv` (below) with the panels. In `mesh`, look at
   `volume_fraction` and `points_in_no_tetrahedron_off_wall` (see *The
   mesh*).

Files in `analysis/paraview/<case>/`:

| file | contents |
|---|---|
| `volume_t012.vtu` | one per snapshot: points (m), tetrahedra, point data `velocity_cfd`, `velocity_<label>` (m/s), `velocity_error_<label>` (\|u_pred - u_cfd\|), `pressure_cfd`, `pressure_<label>` (gauge Pa), `velocity_cfd_t000` (the CFD field a pair run is given), `sac` (0/1), `wall_distance` (m) |
| `volume.pvd` | the snapshots as one time series (time = snapshot index) |
| `wall.vtp` | the wall mesh with `node_type` (0 wall, 1 sac, 2 inlet, 3 and 4 outlets) and `sac` |
| `seeds.vtp`, `seeds.csv` | streamline seeds: 40 spread over the sac interior (`region` 0) and 20 across the neck (`region` 1), at least 0.2 mm from the wall (`--sac-seeds`, `--neck-seeds`, `--seed-min-wall-mm`, `--neck-band-mm`) |
| `errors.csv` | per label and snapshot, the evaluation's metrics of that field (the same numbers as `evaluate`): `sac_velocity_rel_l2` (the sac-only relative L2 velocity error), `velocity_rel_l2`, MAE, `sac_velocity_error_share`; for pair runs also `persistence_src0`, the given snapshot 0 used as the prediction. It shows how much of the target the given field alone explains |
| `summary.json` | runs and checkpoint steps, the case's split part per run (`unseen`), the errors, mesh and seed checks |
| `mesh.npz` | the tetrahedra; a rerun on the same case (other snapshots) reuses them |

The seeds depend only on the geometry: they are the same for every
snapshot and every field. The neck is the points within 0.5 mm of the
other side of the sac region's boundary (`ProcessedCase.sac_mask`, as in
the `sac_` metrics). A point counts only if it reaches that side without
passing through a wall, so a neighbouring artery behind the sac wall
gets no seeds. The seeds are picked by farthest-point sampling, which is
deterministic.

In ParaView, use one Stream Tracer With Custom Source per field: input the
volume, seed source `seeds.vtp`, vectors `velocity_cfd` or
`velocity_<label>`, integration direction both. All the tracers share one
volume reader and one seed source.

**The mesh.** The processed cases have the CFD's volume points but not its
cells, and a stream tracer needs cells. The points are triangulated (3D
Delaunay) and every tetrahedron outside the fluid is removed
([src/data/tetmesh.py](src/data/tetmesh.py)). A tetrahedron is removed if:

- one of its edges passes through a wall triangle or has its midpoint
  outside the wall (these are the tests the geodesic graph uses);
- its centroid is outside the wall;
- it is flat.

Without this step Delaunay fills the convex hull: the bifurcation crotch,
the space between branches, and the gap where a sac touches its parent
artery. Streamlines would then jump between vessels there. Each point
keeps its CFD (or predicted) value, and ParaView interpolates linearly
within a tetrahedron.

Delaunay does not follow the wall exactly where two walls are closer than
the wall nodes' spacing. Thin slivers next to those walls are then lost
with the bridging tetrahedra. In the test, two tubes 0.2 mm apart lose
0.6% of their volume, and no tetrahedron joins them. `volume_fraction` is
the share of the volume inside the wall mesh (rims closed) that the kept
tetrahedra fill. `points_in_no_tetrahedron_off_wall` counts interior
points that lost all their cells. If it is not near 0, open the volume
with Extract Surface in ParaView and look for holes; streamlines stop at
holes. If many points on the wall lose their cells,
`--wall-tolerance-mm 0.005` lets a point lie that far outside the wall
mesh.

**Run directory** `runs/<name>/`: `config.json`, copies of the split and
normalization, `metrics.jsonl`, `train.log`, `last.pt`, `best.pt`,
`status.json`, and `eval_<part>_<checkpoint>.json/.csv` from `evaluate`.

```bash
python -m src.train train --config configs/mlp_baseline.json            # flags override the file
python -m src.train train --config configs/linearno.json
python -m src.train resume runs/mlp_baseline                            # after a time limit
python -m src.train evaluate runs/mlp_baseline --part test              # all 80 snapshots
```

On SIGTERM (Slurm sends it 5 minutes before the time limit) the trainer
finishes the current step, saves `last.pt` and exits with status 75; `resume`
continues with exactly the batches the run would have seen.

## Running on MSI

Everything runs from a clone of this repo using the `tps` conda env; no
install is needed. Settings (dataset root, conda env, Slurm account,
partition, shard count) are in [scripts/msi/config.sh](scripts/msi/config.sh)
and can be overridden from the environment.

1. Get the code onto MSI (after pushing this repo):

   ```bash
   git clone https://github.com/henriklind246/no-intra-hemo.git ~/no-intra-hemo && cd ~/no-intra-hemo
   ```

2. Start an interactive CPU session (adjust the partition if needed):

   ```bash
   srun -N 1 -n 1 -c 4 --mem=16G -t 01:00:00 -p interactive --pty bash
   ```

3. Inventory the raw data. This writes `processed_data/raw_manifest.csv`,
   lists cases with missing files, estimates the processed size, and reports
   how close the oldest raw file is to the 30-day scratch purge:

   ```bash
   scripts/msi/run.sh scan
   ```

4. Inspect one case to settle the open questions about the data (field
   shapes and dtypes, whether coordinates are static, flow split and inlet
   file contents, `wall_data.pt` structure, OBJ-vs-volume unit ratio):

   ```bash
   scripts/msi/run.sh inspect stable_0 -o ~/stable_0_inspect.json
   ```

5. Validate the storage design on one case:

   ```bash
   scripts/msi/run.sh convert stable_0
   ```

6. Convert everything as a Slurm array job (default 64 tasks, 16 at a time),
   followed by an index job:

   ```bash
   scripts/msi/submit_preprocess.sh
   ```

   Pass a file of case ids to convert a subset, e.g. a pilot set:
   `scripts/msi/submit_preprocess.sh pilot_cases.txt`. Logs go to `logs/slurm/`.

7. Check progress and failures at any time; rerun step 6 to resume:

   ```bash
   scripts/msi/run.sh index
   ```

   `scripts/msi/run.sh verify --all` re-checks every processed case against the raw files.

8. Compute the geometry features. They need scipy in the conda env
   (`conda install -n tps scipy` if the first command fails) and the raw wall
   files, so run this before the scratch purge removes them:

   ```bash
   conda run -n tps python -c "import scipy; print(scipy.__version__)"
   ```

   ```bash
   scripts/msi/run.sh features stable_0
   ```

   ```bash
   scripts/msi/submit_features.sh
   ```

   The case list defaults to every processed case. `run.sh index` then
   reports `num_with_geometry`, `geometry_failed` and
   `geometry_with_warnings`.

   **8b. Copy the solver's wall shear stress** out of the raw
   `wall_data.pt` files (needed by `python -m src.train wss`; about 34 MB per
   case, 21 GB in all). It also needs the raw files, so run it **before the
   scratch purge**; it checks the node matching and compares the solver's
   viscosity with the Carreau law used for predicted WSS:

   ```bash
   scripts/msi/run.sh wss stable_0
   ```

   ```bash
   scripts/msi/submit_wss.sh
   ```

9. Make the split once the features are done:

   ```bash
   scripts/msi/run.sh split
   ```

10. Measure which flow-split value belongs to which outlet (about 1 s per
    case, so use an interactive session), then write the normalization
    constants for the committed split, which read that report:

    ```bash
    scripts/msi/run.sh outlets
    ```

    ```bash
    scripts/msi/run.sh normalization --split splits/default.json
    ```

    Commit `splits/default.normalization.json`.

    For the directional features: compute them (a CPU array job, like
    `features`), then write a second normalization next to the plain one,
    `splits/default.directional.normalization.json`, and commit it too.
    Runs use it with `--normalization` (step 11):

    ```bash
    scripts/msi/submit_directions.sh
    ```

    ```bash
    scripts/msi/run.sh normalization --split splits/default.json --directional
    ```

11. Train on a GPU. Jobs get one A100 on `a100-4` for 14 hours by default
    (`TRAIN_PARTITION`, `TRAIN_GRES`, `TRAIN_TIME` in
    [scripts/msi/config.sh](scripts/msi/config.sh)); a run that needs longer
    saves `last.pt` at the limit and continues with `resume`. Every job
    emails `MAIL_USER` (default `$USER@umn.edu`) when it starts, ends or
    fails (`MAIL_TYPE`, `NONE` for no emails). Check the partition's time
    limit:

    ```bash
    sinfo -p a100-4 -o "%P %G %l"
    ```

    A short LinearNO smoke run first (300 steps, validation on 4 cases). Its
    log gives the throughput, peak GPU memory and an ETA, which scales to the
    full run:

    ```bash
    TRAIN_TIME=00:45:00 scripts/msi/submit_train.sh train --config configs/linearno.json --name linearno_smoke --steps 300 --eval-every 150 --eval-max-cases 4 --log-every 20
    ```

    Then the full runs (each its own job), and after each the test evaluation.
    Evaluation jobs get their own, smaller request: one A100 on `a100-4` for
    30 minutes (`EVAL_*` in config.sh; e.g. `EVAL_TIME=01:00:00` for longer):

    ```bash
    scripts/msi/submit_train.sh train --config configs/linearno.json
    ```

    ```bash
    scripts/msi/submit_train.sh train --config configs/mlp_baseline.json
    ```

    ```bash
    scripts/msi/submit_train.sh evaluate runs/linearno --part test
    ```

    **Following a run.** `squeue --me` shows the job and its ID. Every
    `log_every` steps `runs/<name>/train.log` gets a line with step, loss,
    learning rate, points/s, data wait, epoch, peak GPU memory and ETA (the
    ETA counts evaluations once the first has run), and every validation a
    line with its scores; `runs/<name>/metrics.jsonl` has the same as JSON.
    `logs/slurm/aneug-<command>-<jobid>.out` has the job's own output and any
    traceback.

    ```bash
    tail -f runs/linearno/train.log
    ```

    ```bash
    srun --jobid <jobid> --overlap nvidia-smi
    ```

    If a job hits its time limit, it saves `last.pt` 5 minutes before; continue
    with `scripts/msi/submit_train.sh resume runs/<name>`.

**Storage:** `/scratch.global` is purged after 30 days and not backed up. The
processed set is roughly 19% of the raw `blood_data.pt` size (about 440 GB if
all 634 cases are like `stable_0`). Check `groupquota -g rdavis -r`, and set
`ANEUG_ROOT` or `--out-dir` to persistent group storage if the processed data
must outlive the purge.

## Reading processed data

```python
from src.data import ProcessedCase, list_cases, pooled_geometry_stats, pooled_solution_stats

case = ProcessedCase("/scratch.global/$USER/aneug_flow/processed_data/stable_0")
y = case.solution[35]            # (N, 4), memory-mapped
x = case.coordinates             # (N, 3)
r = case.flow_split              # as stored in flowsplit_ratio.txt
g = case.geometry_features[:, :4]   # (N, 4) Model C geometry channels, metres

train = [ProcessedCase(root / c) for c in train_ids]
stats = pooled_solution_stats(train)   # exact per-channel mean/std/min/max
gstats = pooled_geometry_stats(train)  # the same for the geometry features
```

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/python -m pytest
```

The tests build small synthetic cases with the same 21-field `blood_data.pt`
layout as the dataset's `stable_0` case.
