"""Portable exports of automatic motion suggestions, never reviewed labels."""
import csv
from pathlib import Path


FIELDS = ('sequence', 'clip_id', 'start_frame', 'end_frame', 'frame_stride', 'query_mode', 'point_id',
          'query_frame', 'method', 'camera_candidate', 'point_candidate', 'supported_pairs', 'fixed_votes',
          'moving_votes', 'median_residual_px', 'evidence_pairs')


def candidate_rows(*, sequence, clip_id, query_mode, frames, point_ids, query_frames, report):
    report_points = report['points']
    if list(point_ids) != [p['point_id'] for p in report_points] or len(query_frames) != len(point_ids):
        raise ValueError(f'{clip_id}: automatic candidates do not match the query IDs.')
    if len(set(point_ids)) != len(point_ids) or len(frames) < 2:
        raise ValueError(f'{clip_id}: expected unique point IDs and at least two frames.')
    start, end = int(frames[0]), int(frames[-1])
    stride = int(frames[1]) - start
    if stride < 1 or list(frames) != list(range(start, end + 1, stride)):
        raise ValueError(f'{clip_id}: non-uniform source frame stride.')
    source_frames = set(frames)
    if not set(query_frames) <= source_frames:
        raise ValueError(f'{clip_id}: query frame outside the source frames.')
    for query, p in zip(query_frames, report_points):
        if any(e['a'] not in source_frames or e['b'] not in source_frames or e['a'] >= e['b']
               for e in p['evidence']):
            raise ValueError(f'{clip_id}: invalid evidence frame pair for point {p["point_id"]}.')
        yield dict(sequence=sequence, clip_id=clip_id, start_frame=start, end_frame=end, frame_stride=stride,
                   query_mode=query_mode, point_id=p['point_id'], query_frame=int(query), method=report['method'],
                   camera_candidate=report['camera'], point_candidate=p['candidate'],
                   supported_pairs=p['supported_pairs'], fixed_votes=p['fixed_votes'], moving_votes=p['moving_votes'],
                   median_residual_px=p['median_residual_px'], evidence_pairs=';'.join(
                       f'{e["a"]}:{e["b"]}:{e["residual_px"]}:{e["vote"]}' for e in p['evidence']))


def write_candidate_csv(path, rows):
    """Write new output only. Callers verify that the destination is ignored."""
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
