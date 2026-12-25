"""Conservative GT-only motion candidates from an RGB background model.

A homography describes image motion, not world motion. In particular, parallax
can produce a moving candidate and a point moving with the fitted surface can
look fixed. These suggestions are deliberately separate from reviewed labels.
"""
import math

import numpy as np

PAIR_STEP = 2
PAIR_OFFSETS = (1, 3)  # near and farther gaps on the sampled frame grid
FIT_THRESHOLD = 2.0  # all geometry thresholds are in pixels on a 256x256 grid
MIN_PAIRS = 3
VOTE_FRACTION = .75
SUPPORT_MARGIN = 12.0


def project(points, matrix):
    p = points @ matrix[:, :2].T + matrix[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        return p[:, :2] / p[:, 2:]


def _cells(xy):
    return np.clip((xy * (3 / 256)).astype(int), 0, 2) @ [1, 3]


def _fit_background(cv2, x, y, distances):
    # Cap matches in each source cell so one textured patch does not dominate.
    # Hold out every fourth match within each cell before the robust fit.
    cells = _cells(x)
    train, check = [], []
    for cell in range(9):
        ids = np.flatnonzero(cells == cell)
        ids = ids[np.argsort(distances[ids], kind='stable')[:24]]
        check.extend(ids[::4]); train.extend(j for i, j in enumerate(ids) if i % 4)
    if len(train) < 20 or len(check) < 10:
        return None
    h, mask = cv2.findHomography(x[train], y[train], cv2.RANSAC, FIT_THRESHOLD, maxIters=2000)
    if h is None or mask is None or not np.isfinite(h).all():
        return None
    inliers = np.asarray(train)[mask.ravel() > 0]
    if len(inliers) < 18 or min(len(set(_cells(x[inliers]))), len(set(_cells(y[inliers])))) < 4:
        return None
    error = np.linalg.norm(project(x[check], h) - y[check], axis=1)
    agrees = np.isfinite(error) & (error <= FIT_THRESHOLD)
    held = np.asarray(check)[agrees]
    if len(held) < 8 or agrees.mean() < .6 or len(set(_cells(x[held]))) < 3:
        return None
    # Include the spatial support of both the fit and independent inliers.
    support = np.concatenate((inliers, held))
    hulls = tuple(cv2.convexHull(p[support].astype(np.float32)) for p in (x, y))
    drift = float(np.median(np.linalg.norm(x[held] - y[held], axis=1)))
    low = max(1.75, float(np.quantile(error[agrees], .9)))
    return h, hulls, drift, low, max(5., 3 * low), float(agrees.mean()), len(held)


def _matches(cv2, a, b):
    xa, da = a
    xb, db = b
    if da is None or db is None or min(len(da), len(db)) < 2:
        return xa[:0], xb[:0], np.empty(0)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def confident(src, dst):
        return {m.queryIdx: m for pair in matcher.knnMatch(src, dst, k=2) if len(pair) == 2
                for m, n in [pair] if m.distance < .75 * n.distance}

    forward, backward = confident(da, db), confident(db, da)
    mutual = [m for m in forward.values() if m.trainIdx in backward and
              backward[m.trainIdx].trainIdx == m.queryIdx]
    return xa[[m.queryIdx for m in mutual]], xb[[m.trainIdx for m in mutual]], np.array([m.distance for m in mutual])


def suggest_motion(clip):
    """Propose fixed/moving/uncertain labels using only source RGB and GT.

    Sample every other clip frame (including the end), matching near and
    farther pairs to capture visible observations on either side of occlusions. Accumulate GT residual votes only within the spatial
    support of a verified background transform. A moving/fixed call requires
    at least three supported pairs and 75% agreement; uncertain is explicit.
    """
    import cv2

    video, tracks = clip['video'], clip['gt_tracks']
    visible, frames, ids = clip['gt_visible'], clip['frame_indices'], clip['point_ids']
    height, width = video.shape[1:3]
    scale = 256 / np.array([width, height])
    samples = sorted(set(range(0, len(video), PAIR_STEP)) | {len(video) - 1})
    sampler = cv2.SIFT_create(nfeatures=1200)
    size = (min(640, width), max(1, round(height * min(640, width) / width)))
    features = {}
    for i in samples:
        gray = cv2.cvtColor(video[i], cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        points, desc = sampler.detectAndCompute(gray, None)
        features[i] = np.asarray([p.pt for p in points]).reshape(-1, 2) * (256 / np.array(size)), desc

    votes = [[] for _ in ids]
    pairs = []
    for offset in PAIR_OFFSETS:
        for a, b in zip(samples, samples[offset:]):
            x, y, distance = _matches(cv2, features[a], features[b])
            model = _fit_background(cv2, x, y, distance)
            if model is None:
                continue
            h, hulls, drift, low, high, agreement, n_check = model
            af, bf = int(frames[a]), int(frames[b])
            pairs.append(dict(a=af, b=bf, drift_px=round(drift, 3), holdout_agreement=round(agreement, 3),
                              check_inliers=n_check))
            cols = np.flatnonzero(visible[a] & visible[b])
            src, dst = tracks[a, cols] * scale, tracks[b, cols] * scale
            errs = np.linalg.norm(project(src, h) - dst, axis=1)
            for i, (col, error) in enumerate(zip(cols, errs)):
                if not np.isfinite(error) or any(cv2.pointPolygonTest(hull, tuple(p), True) < -SUPPORT_MARGIN
                                                 for hull, p in zip(hulls, (src[i], dst[i]))):
                    continue
                vote = 'fixed' if error <= low else 'moving' if error >= high else 'uncertain'
                votes[col].append(dict(a=af, b=bf, residual_px=round(float(error), 3), vote=vote))

    points = []
    for point, readings in zip(ids, votes):
        n = len(readings)
        fixed = sum(r['vote'] == 'fixed' for r in readings)
        moving = sum(r['vote'] == 'moving' for r in readings)
        label = 'uncertain'
        if n >= MIN_PAIRS:
            if fixed >= math.ceil(VOTE_FRACTION * n):
                label = 'fixed'
            elif moving >= math.ceil(VOTE_FRACTION * n):
                label = 'moving'
        points.append(dict(point_id=int(point), candidate=label, supported_pairs=n, fixed_votes=fixed,
                           moving_votes=moving, median_residual_px=round(float(np.median(
                               [r['residual_px'] for r in readings])), 3) if n else None, evidence=readings))
    drift = [p['drift_px'] for p in pairs]
    camera = 'uncertain'
    if len(drift) >= MIN_PAIRS:
        if np.mean(np.array(drift) <= 1.) >= VOTE_FRACTION:
            camera = 'fixed'
        elif np.mean(np.array(drift) >= 2.) >= .5:
            camera = 'moving'
    return dict(method='sift-mutual-homography-v1', camera=camera, background_pairs=pairs, points=points,
                attempted_pairs=sum(max(0, len(samples)-k) for k in PAIR_OFFSETS))
