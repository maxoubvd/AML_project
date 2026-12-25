from collections.abc import Mapping
import json
import pickle
import zlib
import warnings
from pathlib import Path

import numpy as np


def _read_windows(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(config, dict) and 'clips' in config:
        return _read_clip_manifest(config)
    if not isinstance(config, dict) or set(config) != {"length", "stride", "starts"}:
        raise ValueError("DAVIS windows must define length, stride, and starts.")
    length, stride, starts = config["length"], config["stride"], config["starts"]
    if type(length) is not int or length < 2 or type(stride) is not int or stride < 1:
        raise ValueError("DAVIS windows require integer length >= 2 and stride >= 1.")
    if not isinstance(starts, dict) or not starts:
        raise ValueError("DAVIS starts must map sequence names to frame indices.")
    normalized = {}
    for name, value in starts.items():
        indices = value if isinstance(value, list) else [value]
        if (not name or not indices or any(type(i) is not int or i < 0 for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError(f"{name!r}: expected a start frame or a nonempty list of distinct nonnegative start frames.")
        normalized[name] = [(start, length, stride) for start in indices]
    return normalized, None


def _read_clip_manifest(config):
    if (type(config.get('schema_version')) is not int or config['schema_version'] != 1 or
            config.get('dataset') != 'tapvid_davis' or type(config.get('frame_index_base')) is not int or
            config['frame_index_base'] != 0):
        raise ValueError('Expected a version 1 TAP-Vid DAVIS manifest with zero-based frame indices.')
    mode, entries = config.get('query_mode'), config['clips']
    if mode not in QUERY_POINT_MODES or not isinstance(entries, list) or not entries:
        raise ValueError('DAVIS manifest requires a query_mode and a nonempty clips list.')
    clips = {}
    for entry in entries:
        if not isinstance(entry, dict) or not {'sequence', 'start', 'length', 'stride'} <= entry.keys():
            raise ValueError('Each DAVIS clip requires sequence, start, length, and stride.')
        name, start, length, stride = (entry[key] for key in ('sequence', 'start', 'length', 'stride'))
        if (not isinstance(name, str) or not name or type(start) is not int or start < 0 or
                type(length) is not int or length < 2 or type(stride) is not int or stride < 1):
            raise ValueError(f'Invalid DAVIS clip: {entry!r}')
        spec = (start, length, stride)
        sequence_clips = clips.setdefault(name, [])
        if spec in sequence_clips:
            raise ValueError(f'Duplicate DAVIS clip: {entry!r}')
        sequence_clips.append(spec)
    return clips, mode


def window_id(name, start, end, stride):
    return f"{name}:{start}-{end}:s{stride}"


QUERY_POINT_MODES = ("first-visible", "first-frame")


def load_tapvid(path, subset_file=None, *, windows_file=None, query_points=None):
    """Load DAVIS for query-first scoring, optionally on a manifest of exact clips.

    Version 1 manifests specify per-clip starts, lengths and strides plus a
    query policy. The legacy common ``length`` / ``stride`` / ``starts`` format
    is also accepted. Without a manifest policy or explicit override, use
    ``first-visible``. ``first-frame`` keeps only initially visible points.
    A subset file restricts sequences in the manifest; its split tags are metadata.
    """
    clips, manifest_mode = _read_windows(windows_file) if windows_file is not None else (None, None)
    if manifest_mode is not None and query_points is not None and query_points != manifest_mode:
        raise ValueError('Explicit query_points differs from the DAVIS manifest query_mode.')
    mode = query_points if query_points is not None else manifest_mode or 'first-visible'
    if mode not in QUERY_POINT_MODES:
        raise ValueError(f'Invalid DAVIS query point mode: {mode!r}')
    names = Path(subset_file).read_text().split() if subset_file else clips
    if names is not None and clips is not None:
        missing = set(names) - clips.keys()
        if missing:
            raise ValueError(f'DAVIS sequences missing from the manifest: {", ".join(sorted(missing))}')

    with open(path, "rb") as f:
        dataset = pickle.load(f)

    for name in dataset if names is None else names:
        source = dataset[name]
        if clips is None:
            yield _make_sample(name, source, slice(None), mode, windowed=False)
            continue
        for start, length, stride in clips[name]:
            end = start + (length - 1) * stride
            if end >= len(source["video"]):
                raise ValueError(f"{name}: window ends at frame {end}, but video has {len(source['video'])} frames.")
            sample = _make_sample(name, source, slice(start, end + 1, stride), mode, windowed=True)
            sample['window_id'] = window_id(name, start, end, stride)
            yield sample


class UnscorableWindow(ValueError):
    """Window has no ground-truth positions eligible for tracking metrics."""


def _full_windows(size, start, length, overlap):
    """Yield half-open windows and stop as soon as the last source frame is covered."""
    while start < size:
        stop = min(start + length, size)
        yield start, stop
        if stop == size:
            break
        start = stop - overlap


def iter_davis(data, *, frame_length, clips_per_video=None, overlap=0, start_frame=0,
               video_names=None, video_count=None, max_points=None,
               query_points="first-visible", seed=0):
    """Yield annotated RGB clips without accumulating previous windows.

    Omit clips_per_video for full coverage from start_frame, ending in a shorter
    clip if necessary. With no video selection this covers all videos, sorted by
    name. Unscorable windows (including singleton tails) are reported by warning;
    their frames are never padded or shifted. Set a count for strict fixed windows.

    ``data`` is a trusted DAVIS pickle path or the already loaded notebook dict.
    Specify video_names and/or video_count (first N alphabetically if unnamed).
    Video names keep the given order; video_count takes the first N of that list.
    Consecutive windows start ``frame_length - overlap`` frames apart. Requests
    for a fixed count extending past a video raise rather than shortening clips.
    ``max_points`` is a cap per clip (None = all eligible points); subsampling is
    without replacement and reproducible by seed, video name and original start.
    Output matches load_tapvid: query (t,x,y) in clip-relative time/source pixels,
    original frame_indices and point_ids, full GT tracks and visibility. RGB frames
    are copied so keeping a small returned clip doesn't retain the source video.
    """
    def integer(value, minimum, label):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{label} must be an integer >= {minimum}.")

    if clips_per_video is not None:
        integer(clips_per_video, 1, 'clips_per_video')
    for value, minimum, label in ((frame_length, 2, 'frame_length'),
                                  (overlap, 0, 'overlap'), (start_frame, 0, 'start_frame'), (seed, 0, 'seed')):
        integer(value, minimum, label)
    if overlap >= frame_length:
        raise ValueError("overlap must be smaller than frame_length.")
    if video_count is not None:
        integer(video_count, 1, 'video_count')
    if max_points is not None:
        integer(max_points, 1, 'max_points')
    if clips_per_video is not None and video_names is None and video_count is None:
        raise ValueError("Specify video_names or video_count for fixed-count sampling.")
    if query_points not in QUERY_POINT_MODES:
        raise ValueError(f"Invalid DAVIS query point mode: {query_points!r}")
    if not isinstance(data, Mapping):
        with open(data, 'rb') as f:
            data = pickle.load(f)
    names = (sorted(data) if video_names is None else
             [video_names] if isinstance(video_names, str) else list(video_names))
    if not names or len(set(names)) != len(names) or any(n not in data for n in names):
        raise ValueError(f"Expected distinct DAVIS video names from the dataset; got {names!r}.")
    if video_count is not None and video_count > len(names):
        raise ValueError(f"Requested {video_count} videos but only {len(names)} are available.")
    names = names[:video_count]
    step = frame_length - overlap
    for name in names:
        size = len(data[name]['video'])
        if start_frame >= size:
            raise ValueError(f"{name}: start frame {start_frame} outside video of length {size}.")
        if clips_per_video is not None:
            end = start_frame + (clips_per_video - 1) * step + frame_length - 1
            if end >= size:
                raise ValueError(f"{name}: requested end frame {end}, but last frame is {size - 1}.")

    for name in names:
        size = len(data[name]['video'])
        windows = (_full_windows(size, start_frame, frame_length, overlap) if clips_per_video is None else
                   ((s, s + frame_length) for s in range(start_frame, start_frame + clips_per_video * step, step)))
        for start, stop in windows:
            rng = np.random.default_rng([seed, zlib.crc32(name.encode()), start])
            try:
                clip = _make_sample(name, data[name], slice(start, stop), query_points,
                                    windowed=True, max_points=max_points, rng=rng)
            except UnscorableWindow as exc:
                if clips_per_video is not None:
                    raise
                warnings.warn(f'Unscorable window: {exc}', RuntimeWarning, stacklevel=2)
                continue
            clip['video'] = clip['video'].copy()
            clip['window_id'] = window_id(name, start, stop - 1, 1)
            clip['sampling'] = dict(frame_length=frame_length, clips_per_video=clips_per_video,
                                    overlap=overlap, start_frame=start_frame, video_names=list(names),
                                    max_points=max_points, query_points=query_points, seed=seed)
            clip['sampling']['actual_frame_length'] = stop - start
            yield clip


def sample_davis(data, **options):
    """Return iter_davis results as a list; use iter_davis for whole-dataset jobs."""
    return list(iter_davis(data, **options))


def _make_sample(name, source, selection, query_points, *, windowed, max_points=None, rng=None):
    video = source["video"][selection]
    _, h, w, _ = video.shape
    frame_indices = np.arange(len(source["video"]))[selection]
    tracks = source["points"][:, selection].transpose(1, 0, 2)
    visible = ~source["occluded"][:, selection].T
    valid = visible[0] if query_points == "first-frame" else visible.any(axis=0)
    ids = np.flatnonzero(valid)
    eligible_count = len(ids)
    if max_points is not None and len(ids) > max_points:
        ids = np.sort(rng.choice(ids, size=max_points, replace=False))
    tracks = tracks[:, ids] * np.array([w, h])
    visible = visible[:, ids]
    first = visible.argmax(axis=0)
    if (windowed or query_points == "first-frame") and not np.any(
        visible & (np.arange(len(video))[:, None] > first)
    ):
        raise UnscorableWindow(f"{name} (frames {frame_indices[0]}–{frame_indices[-1]}): no visible ground-truth positions after a {query_points} query.")
    queries = np.column_stack((first, tracks[first, np.arange(len(first))]))
    return {
        "name": name,
        "video": video,
        "queries": queries,
        "gt_tracks": tracks,
        "gt_visible": visible,
        "frame_indices": frame_indices,
        "point_ids": ids,
        "eligible_point_count": eligible_count,
    }