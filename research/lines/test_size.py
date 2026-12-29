"""size.py on a box whose sizes are known, turned on the board, with the noise of a scan."""

import numpy as np

import size


def box(turn=0.4, noise=0.12, seed=0, only=None):
    r = np.random.default_rng(seed)
    l, w, h = 60.0, 40.0, 25.0
    faces = {
        "top": lambda n: np.c_[r.uniform(-l / 2, l / 2, n), r.uniform(-w / 2, w / 2, n), np.full(n, h)],
        "x-": lambda n: np.c_[np.full(n, -l / 2), r.uniform(-w / 2, w / 2, n), r.uniform(3, h, n)],
        "x+": lambda n: np.c_[np.full(n, l / 2), r.uniform(-w / 2, w / 2, n), r.uniform(3, h, n)],
        "y-": lambda n: np.c_[r.uniform(-l / 2, l / 2, n), np.full(n, -w / 2), r.uniform(3, h, n)],
        "y+": lambda n: np.c_[r.uniform(-l / 2, l / 2, n), np.full(n, w / 2), r.uniform(3, h, n)],
    }
    p = np.vstack([f(4000 if k == "top" else 1500) for k, f in faces.items() if only is None or k in only])
    c, s = np.cos(turn), np.sin(turn)
    return (p + r.normal(0, noise, p.shape)) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [140, 120, 0]


def test_a_turned_box_is_measured():
    for seed in range(4):
        m = size.measure(box(turn=0.3 * seed, seed=seed))
        assert abs(m["length"][0] - 60) < 0.05 and abs(m["width"][0] - 40) < 0.05 and abs(m["height"][0] - 25) < 0.05, m


def test_a_side_not_scanned_gives_no_width():
    m = size.measure(box(only=("top", "x-", "x+", "y-")))
    assert abs(m["length"][0] - 60) < 0.05 and np.isnan(m["width"][0])
    # the short sides' distance alone is no length that is 20 mm off
    truth = {"length": 60.0, "width": 40.0, "height": 25.0}
    m = size.measure(box(only=("top", "x-", "y-", "y+")), truth)
    assert np.isnan(m["length"][0]) and abs(m["width"][0] - 40) < 0.05


def test_the_exports_format_is_read(tmp_path):
    p = box()
    r = np.zeros(len(p), np.dtype([("p", "<f4", 3), ("c", "u1", 3)]))
    r["p"] = p
    f = tmp_path / "scan.ply"
    f.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(p)
                  + b"".join(b"property float %c\n" % c for c in b"xyz") + b"".join(b"property uchar %s\n" % c for c in (b"red", b"green", b"blue")) + b"end_header\n" + r.tobytes())
    assert np.allclose(size.ply.read(f), p, atol=1e-4)
