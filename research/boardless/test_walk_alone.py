"""python -m pytest research/boardless/test_walk_alone.py: the judge of a walk with no board, on a way whose errors are known."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from geom import exp  # noqa: E402
from walk_alone import judge, way_of  # noqa: E402


def test_the_judge_finds_the_size_a_loss_and_the_parts_of_a_way_in_a_world_of_its_own(tmp_path):
    t = np.arange(0, 60, 1 / 30)
    C = np.c_[900 * np.sin(t / 5), 700 * np.cos(t / 7), 300 * np.sin(t / 3)]
    R = exp(np.c_[0.4 * np.sin(t / 4), t / 10, 0.2 * np.cos(t / 6)])
    T = -np.einsum("nij,nj->ni", R, C)
    ts = (1e15 + t * 1e9).astype(np.int64)

    def told(i, A, b, size):
        """The pose `i` in a world the reference's points X are in at size (A X + b)."""
        return R[i] @ A.T, size * (T[i] - R[i] @ A.T @ b)

    own, part, stray = (exp([0.3, 1.0, -0.2]), np.array([500.0, -90, 40]), 1.02), (exp([1.0, 0.1, 0]), np.array([10.0, 20, 30]), 1.02), (exp([0, 0, 2.0]), np.zeros(3), 0.95)
    lines = []
    for i, x in enumerate(t):
        world, pose, n = (own, "map", 0) if 1 <= x < 20 or 30 <= x < 45 else (part, "apart", 1) if 22 <= x < 30 else (stray, "apart", 2) if x >= 48 else (None, "lost", 0)
        if x == 30:
            # a point of the part in the map: both from the reference's
            A = own[0] @ part[0].T
            lines.append({"t_s": x, "event": "joined", "part": 1, "r": A.tolist(), "t": (1.02 * (own[1] - A @ part[1])).tolist()})
        r, p = told(i, *world) if world else (None, None)
        lines.append({"ts_ns": int(ts[i]) + 900, "pose": pose, "part": n, "r": r.tolist() if world else None, "t": p.tolist() if world else None})
    file = tmp_path / "boardless.jsonl"
    file.write_text("\n".join(map(json.dumps, lines)))

    o = judge(way_of(file), dict(ts=ts, R=R, T=T, ok=np.ones(len(t), bool)))
    assert abs(o["size"] - 1.02) < 1e-4 and all(abs(s - 1.02) < 1e-3 for _, s in o["sizes"]) and len(o["sizes"]) == 5
    assert abs(o["share"]["joined"] - 8 / 60) < 1e-3 and abs(o["share"]["apart"] - 0.2) < 1e-3 and abs(o["share"]["lost"] - 0.1) < 1e-3 and abs(o["first_pose_s"] - 1) < 0.05
    assert [(round(a), round(b), end) for a, b, end in o["spells"]] == [(20, 2, "a new part, 1, joined 8.0 s later"), (45, 3, "a new part, 2, never joined")]
    assert o["with its size"]["mm"][1] < 0.1 and o["with its size"]["deg"][1] < 0.01 and 3 < o["as told"]["mm"][0] < 40
    one, two = o["parts"]
    assert one["joined_s"] is not None and one["deg"] < 0.5 and two["joined_s"] is None and abs(two["size"] - 0.95) < 1e-3
