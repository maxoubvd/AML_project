from pathlib import Path
import numpy as np


def estimate_cached(estimator, video, sequence,
                    cache_dir="cache/depth"):

    path = Path(cache_dir) / estimator.name / f"{sequence}.npz"

    if path.exists():
        with np.load(path) as data:
            return dict(data)

    result = estimator.estimate(video)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)

    return result