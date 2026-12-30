"""The judge of a twin's run, on lines whose numbers are known."""

import numpy as np

import judge


def rows(n=200, seed=0):
    """A camera that is `off` from where it should be, before a wall across z; the twin and the reference are right, the laser's plane is not."""
    r = np.random.default_rng(seed)
    off = r.normal(0, 20, (n, 3))
    own = np.linspace(-0.01, 0.02, 12)
    out, T = [], []
    for i in range(n):
        T.append([100.0 + i, 0, 500])
        # the wall looks at the camera, along -z of the map; the camera is at -T
        said = off[i] @ [0, 0, -1.0]
        told = -(np.array([-100.0 - i, 0, -500]) - off[i])
        out.append({"ts_ns": 1000 * i, "t_s": i / 30, "pose": "map", "ms": 10.0, "looked": 100, "points": 60, "r": np.eye(3).tolist(), "t": told.tolist(),
                    "twin": {"looked": 100, "not_found": 30, "hidden": 10, "hidden_found": 1, "before": 5, "left_out": 12, "ms": 0.3},
                    "twin_line": {"points": 150, "seen": 140, "along": [None, *own[1:].tolist()], "walls": [{"of": 3, "normal": [0, 0, -1.0], "mm": said, "spread_mm": 2.0, "points": 100, "far_mm": 1000.0}], "ms": 0.1}})
    return out, dict(ts=1000 * np.arange(n), R=np.tile(np.eye(3), (n, 1, 1)), T=np.array(T), ok=np.ones(n, bool)), own


def test_the_wall_tells_the_pose():
    lines, ref, own = rows()
    assert judge.points(lines)["hidden"] == 2000
    got = judge.line(lines)
    assert np.isnan(got[0]) and np.allclose(got[1:], own[1:])
    x = judge.walls(lines, ref)
    assert x.shape == (200, 2) and np.allclose(x[:, 0], x[:, 1], atol=1e-6)
    assert judge.way(lines, ref)["told"] == 200


def test_a_run_without_a_twin_is_judged_too():
    lines, ref, _ = rows()
    for r in lines:
        del r["twin"], r["twin_line"]
    assert judge.points(lines) == {} and judge.line(lines) is None
    assert judge.way(lines, ref)["lost"] == 0


def test_a_slip_is_told_once_and_nothing_else_is():
    """The camera is right for ten seconds, then slips by 50 mm across the wall, and later by as much along it, which no wall tells."""
    lines, ref, _ = rows(600)
    for i, r in enumerate(lines):
        slip = np.array([0, 0, 50.0]) if 300 <= i < 390 else np.array([50.0, 0, 0]) if 450 <= i < 540 else np.zeros(3)
        r["t"] = (np.array([100.0 + i, 0, 500]) + slip).tolist()
        r["twin_line"]["walls"][0]["mm"] = float(slip @ [0, 0, -1.0]) + (-1) ** i * 4
    (a, b, said, true), = judge.alarm(lines, ref, 30)
    assert 10 < a < 11 and 13 < b < 14 and abs(said + 50) < 5 and abs(true + 50) < 1
