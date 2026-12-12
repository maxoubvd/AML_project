# VGGT 2D checkpoint evaluation: Juggle

The canonical Juggle sample (`juggle_5`, 150 frames at 640 × 360, 461 official
queries) was evaluated by reassembling the saved VGGT query-group checkpoints
in `C:\Users\98910\Downloads\juggle_5-00813de2ca`. No VGGT inference or depth
generation was run.

## Checkpoint and input validation

- The folder contains `manifest.json` and exactly 147 `group_<time>.npz` files.
- The 147 checkpoint times exactly match the manifest's 147 query groups.
  Each file's fingerprint, query time, point indices, and array shapes match
  the manifest; the groups assign each of the 461 official query indices once.
- The checkpoint manifest's video, query, and cached-geometry hashes match the
  canonical sample and VGGT depth/intrinsics/pose cache. This verifies these
  saved tracks belong to the inputs evaluated here.
- Group `tracks` and `visible` arrays were assembled into `(T, N, 2)` original
  pixel coordinates and `(T, N)` visibility, preserving official query order.

## 2D metric protocol

Ground-truth 2D tracks were projected from canonical camera-space
`tracks_XYZ` using the sample intrinsics:
`u = fx * X/Z + cx`, `v = fy * Y/Z + cy`. Ground-truth visibility is the
canonical `visibility` array. The official TAP-Vid metric
(`tapnet.tapvid.evaluation_datasets.compute_tapvid_metrics`) was used with
coordinates scaled to 256 × 256 using the same per-axis scaling as the shared
project evaluator. Official queries were kept in file order and converted
from `(x, y, t)` to the metric's `(t, y, x)` query format; track coordinates
remain `(x, y)`.

The metric uses `query_mode="strided"`: 458 of the 461 query tracks are already
ground-truth visible before their query frame, so the `first` mode's assumption
that all pre-query frames are unobserved would incorrectly mask valid
observations. `strided` excludes the query frame itself and scores both sides
of each query, consistent with these bidirectional saved tracks.

| Sequence | 2D-AJ | APD | OA |
|---|---:|---:|---:|
| Juggle | 0.200360 (20.04%) | 0.313261 (31.33%) | 0.894350 (89.43%) |

## Comparison with existing 3D result

The existing end-to-end VGGT 3D row in
[`vggt_3d_vggt_juggle_5.csv`](../3d/vggt_3d_vggt_juggle_5.csv) reports
3D-AJ 0.014809 (1.48%), APD_3D 0.028885 (2.89%), and OA 0.895025 (89.50%).
The 2D-AJ is higher than 3D-AJ, while occlusion accuracy is similar. These
AJ and APD values are from different metrics and coordinate spaces, so this
is a contextual comparison, not a directly comparable score or a causal
diagnosis of the 3D result.
