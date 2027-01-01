"""Experimental forward VGGT adapter with predicted anchors, not registered in evaluate.py."""
import numpy as np

from src.tracking.vggt import VGGTTracker2D


class ChainedVGGTTracker2D(VGGTTracker2D):
    name = 'vggt_chained'

    def _infer_suffix(self, images, query_xy, *, reverse=False):
        """Use the final coordinate of one block as the next block's query.

        Visibility scores do not gate relays. A nonfinite or out-of-crop relay
        permanently loses that point, but it stays in the output and scoring.
        An unpredicted target gets a finite off-image miss and NaN raw scores
        (Boolean invisible). No fallback to a previous anchor or to GT.
        """
        if reverse:
            raise ValueError('Experimental chained VGGT supports forward inference only.')
        size = self.window_size
        if size is None or len(images) <= size:
            return super()._infer_suffix(images, query_xy)

        bounds = np.array(images.shape[-2:][::-1])  # (width, height) in model pixels
        miss = -bounds.astype(np.float32)  # maps far outside the original image as well
        shape = (len(images), len(query_xy))
        tracks = np.empty((*shape, 2), dtype=np.float32)
        tracks[:] = miss
        vis = np.full(shape, np.nan, dtype=np.float32)
        conf = np.full_like(vis, np.nan)
        cols = np.arange(len(query_xy))
        anchors = query_xy

        for start in range(0, len(images) - 1, size - 1):
            if not len(cols):
                break  # every remaining target stays an explicit miss
            end = min(start + size, len(images))
            pos, v, c = self._infer(images[start:end], anchors)
            if pos.shape != (end - start, len(cols), 2) or v.shape != pos.shape[:2] or c.shape != v.shape:
                raise ValueError(f'Unexpected chained VGGT output shape for block starting at {start}.')
            finite = np.isfinite(pos).all(axis=-1)
            skip = int(start != 0)  # never overwrite the prior block's final prediction
            tracks[start + skip:end, cols] = np.where(finite[skip:, :, None], pos[skip:], miss)
            vis[start + skip:end, cols] = np.where(finite[skip:], v[skip:], np.nan)
            conf[start + skip:end, cols] = np.where(finite[skip:], c[skip:], np.nan)
            last = pos[-1]
            can_relay = finite[-1] & ((0 <= last) & (last < bounds)).all(axis=-1)
            cols, anchors = cols[can_relay], last[can_relay]
        return tracks, vis, conf
