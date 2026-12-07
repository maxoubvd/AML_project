import io
import numpy as np
from pathlib import Path
from PIL import Image


def load_tapvid3d(path, subset_file=None):
    """Load TAPVid-3D sequences.

    Tracks are frame-first, in the camera frame of each frame: (T, N, 3).
    Queries are (t, x, y) in pixels of the original resolution.

    Query protocol (team decision): the official benchmark queries
    stored in the file (`queries_xyt`, in (x, y, t) order) are used, so
    every row of the 3D tables is scored on the same queries as the
    TAPVid-3D paper. All tracks are kept, in the order of the file.

    Files without `queries_xyt` (e.g. some WorldTrack samples) fall back
    to the query-first protocol: tracks that are never visible are
    dropped, and each remaining track is queried at its first visible
    frame, at the projection of its GT 3D position. The fallback is
    reported with a printed warning.
    """

    files = sorted(Path(path).rglob("*.npz"))

    if subset_file:
        names = Path(subset_file).read_text().split()
        files = [p for p in files if p.stem in names]

    for file in files:
        with np.load(file) as data:
            video = np.stack([
                np.array(Image.open(io.BytesIO(b)).convert("RGB"))
                for b in data["images_jpeg_bytes"]
            ])

            tracks = data["tracks_XYZ"]
            visible = data["visibility"].astype(bool)
            intrinsics = data["fx_fy_cx_cy"]

            official = (
                data["queries_xyt"] if "queries_xyt" in data else None
            )

        if official is not None:
            # (x, y, t) -> (t, x, y)
            queries = official[:, [2, 0, 1]].astype(np.float64)

        else:
            print(f"{file.stem}: no queries_xyt, using query-first queries")

            valid = visible.any(axis=0)
            tracks = tracks[:, valid]
            visible = visible[:, valid]

            first = visible.argmax(axis=0)
            xyz = tracks[first, np.arange(len(first))]

            uv = (
                xyz[:, :2] / xyz[:, 2:3]
                * intrinsics[:2] + intrinsics[2:]
            )

            queries = np.column_stack((first, uv))

        yield {
            "name": file.stem,
            "video": video,
            "queries": queries,
            "gt_tracks": tracks,
            "gt_visible": visible,
            "intrinsics": intrinsics,
        }
