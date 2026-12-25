"""Preview or freeze custom DAVIS windows one by one, without running a tracker.

Notebook (with AML_project on sys.path), using an already loaded DAVIS dict:

    from src.datasets.tapvid import sample_davis
    clips = sample_davis(dataset, video_names=['dance-twirl'], frame_length=20,
                         clips_per_video=4, overlap=5, max_points=15, seed=7)
    frames, queries = clips[0]['video'], clips[0]['queries']

CLI from AML_project: python -m scripts.plan_davis_windows --help
"""
import argparse
from pathlib import Path

from src.datasets.tapvid import QUERY_POINT_MODES, iter_davis
from src.datasets.selection import save_selection


def prepare_windows(data, *, freeze_dir=None, **options):
    """Return lightweight preview rows; save exact inputs only if freeze_dir is given."""
    dest = Path(freeze_dir) if freeze_dir is not None else None
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, clip in enumerate(iter_davis(data, **options)):
        frames = clip['frame_indices']
        filename = f'clip_{i:03}.npz'
        if dest is not None:
            save_selection(dest / filename, clip)
        rows.append(dict(file=filename, window=clip['window_id'], start=int(frames[0]),
                         end=int(frames[-1]), length=len(frames), points=len(clip['point_ids']),
                         point_ids=clip['point_ids'].tolist(),
                         query_frames=frames[clip['queries'][:, 0].astype(int)].tolist()))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/tapvid_davis/tapvid_davis/tapvid_davis.pkl'))
    p.add_argument('--video-names', nargs='+', help='Source video names in the desired order')
    p.add_argument('--video-count', type=int, help='Number of source videos; alphabetical order if unnamed')
    p.add_argument('--frame-length', type=int, required=True)
    p.add_argument('--clips-per-video', type=int, help='Omit for full coverage with shorter final windows')
    p.add_argument('--freeze-dir', type=Path, help='Optional new output directory; otherwise preview only')
    p.add_argument('--overlap', type=int, default=0, help='Shared frames between adjacent clips')
    p.add_argument('--start-frame', type=int, default=0)
    p.add_argument('--max-points', type=int, help='Point cap per clip; omit for all eligible points')
    p.add_argument('--query-points', choices=QUERY_POINT_MODES, default='first-visible')
    p.add_argument('--seed', type=int, default=0)
    try:
        rows = prepare_windows(**vars(p.parse_args()))
    except ValueError as exc:
        p.error(str(exc))
    for row in rows:
        print(f"{row['window']}  {row['points']} points")


if __name__ == '__main__':
    main()
