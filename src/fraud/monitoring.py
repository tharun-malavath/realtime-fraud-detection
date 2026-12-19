"""Population Stability Index for drift monitoring."""
from __future__ import annotations

import numpy as np


def psi(reference, current, bins: int = 10) -> float:
    """< 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift. NaNs get their own bin."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    r_nan, c_nan = np.isnan(reference).mean(), np.isnan(current).mean()
    ref, cur = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        r, c = np.array([1 - r_nan]), np.array([1 - c_nan])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(reference)
        c = np.histogram(cur, edges)[0] / len(current)
    r, c = np.append(r, r_nan), np.append(c, c_nan)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))
