"""The camera: the lens (../shared/lens.py), poses world to camera, and medians by group."""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from shared.lens import project, rays  # noqa: E402, F401
from shared.space import exp as rotation  # noqa: E402, F401


def pinhole(uv_z, K):
    """Pixels of camera points through a camera without a lens (3x3 K)."""
    return uv_z[..., :2] / uv_z[..., 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]


def centres(R, t):
    return -np.einsum("nji,nj->ni", R, t)


def to_world(R, t, Y):
    """Points (n, 3) given each in its own camera."""
    return np.einsum("nji,nj->ni", R, Y - t)


def grouped_median(key, value, least=1):
    """(keys, median of the values under each, how many), keys with fewer than `least` left out."""
    o = np.lexsort((value, key))
    k, v = key[o], value[o]
    s = np.r_[0, np.where(np.diff(k))[0] + 1, len(k)] if len(k) else np.zeros(1, int)
    n = np.diff(s)
    m = (v[s[:-1] + (n - 1) // 2] + v[s[:-1] + n // 2]) / 2
    ok = n >= least
    return k[s[:-1]][ok], m[ok], n[ok]


def sigma(x):
    """Spread about zero that outliers do not move."""
    return float(1.4826 * np.median(np.abs(x))) if len(x) else float("nan")
