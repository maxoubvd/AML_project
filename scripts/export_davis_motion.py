"""Combine the automatic suggestions embedded in existing DAVIS review pages.

Read only the small JSON header before the embedded RGB images. This does not
open a dataset, recompute labels, or access human-reviewed browser storage.
"""
import argparse
import json
from pathlib import Path

from scripts.review_davis_gt import require_ignored
from src.datasets.davis_motion_csv import candidate_rows, write_candidate_csv


def read_page_metadata(path):
    start, boundary = b'const d=', b',"images":['
    header = bytearray()
    with Path(path).open('rb') as f:
        size = f.seek(0, 2)
        f.seek(max(0, size - 128))
        if not f.read().rstrip().endswith(b'</html>'):
            raise ValueError(f'Incomplete reviewer HTML: {path}')
        f.seek(0)
        while len(header) < 8 * 1024**2:
            chunk = f.read(64 * 1024)
            if not chunk:
                break
            header.extend(chunk)
            begin = header.find(start)
            end = header.find(boundary, begin + len(start)) if begin >= 0 else -1
            if end >= 0:
                return json.loads(bytes(header[begin + len(start):end]) + b'}')
    raise ValueError(f'No DAVIS metadata header before the embedded images: {path}')


def collect_candidates(pages):
    rows, seen = [], set()
    for path in pages:
        m = read_page_metadata(path)
        if 'suggestions' not in m:
            raise ValueError(f'No automatic motion suggestions in {path}')
        group = (m['clipId'], m['queryMode'])
        if group in seen:
            raise ValueError(f'Duplicate clip and query policy {group}: {path}')
        seen.add(group)
        rows.extend(candidate_rows(sequence=m['sequence'], clip_id=m['clipId'], query_mode=m['queryMode'],
                                   frames=m['frames'], point_ids=m['pointIds'], query_frames=m['queryFrames'],
                                   report=m['suggestions']))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('results/gt-review'))
    p.add_argument('--pattern', default='*-full-auto.html', help='Glob relative to the review directory')
    p.add_argument('--expect-subsets', type=Path, nargs='+', help='Verify exact sequence coverage from subset files')
    p.add_argument('--output', type=Path, required=True, help='New Git-ignored CSV path')
    args = p.parse_args()
    try:
        output = require_ignored(args.output)
        if output.exists():
            raise FileExistsError(f'Choose a new output file: {output}')
        pages = sorted(args.directory.glob(args.pattern))
        if not pages:
            raise ValueError(f'No reviewers found in {args.directory} for {args.pattern!r}')
        rows = collect_candidates(pages)
        sequences = {r['sequence'] for r in rows}
        if args.expect_subsets:
            expected = {name for path in args.expect_subsets for name in path.read_text().split()}
            if sequences != expected:
                raise ValueError(f'Sequence coverage mismatch: missing {sorted(expected - sequences)}, '
                                 f'unexpected {sorted(sequences - expected)}')
        output.parent.mkdir(parents=True, exist_ok=True)
        write_candidate_csv(output, rows)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
    print(f'{len(rows)} automatic point candidates from {len(sequences)} videos ({len(pages)} pages): {output}')


if __name__ == '__main__':
    main()
