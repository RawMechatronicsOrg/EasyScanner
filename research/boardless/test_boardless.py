"""python -m pytest research/boardless (numpy, opencv-python): the parts and the tracker, on exactly known data, in five minutes."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adjust import adjust  # noqa: E402
from geom import STILL, Camera, Motion, centre, exp, log, project, solve_pose, volume_error  # noqa: E402
from gyro import NOMINAL, Gyro  # noqa: E402
from inertia import Accelerometer, Inertia, fused  # noqa: E402
from patches import Pieces, align, pyramid, slide  # noqa: E402
from sequence import Frame  # noqa: E402
from tracker import LOST, Out, Tracker  # noqa: E402

CAM = Camera(np.array([[729.0, 0, 480], [0, 725.5, 360], [0, 0, 1]]), np.array([0.162, -0.375, 0, 0, 0]), 960, 720)


def seen(pose, motion, seed=0):
    X = np.random.default_rng(seed).uniform([-100, -100, -120], [360, 450, 0], (300, 3))
    px = project(CAM, pose, X, motion)
    ok = (px > 5).all(1) & (px[:, 0] < 955) & (px[:, 1] < 715)
    return X[ok], px[ok]


def test_a_pose_comes_back_through_the_rolling_shutter_and_not_without_it():
    R = exp([0.3, -0.2, 0.1])
    pose = R, -R @ np.array([150, 200, -420.0])
    m = Motion(np.array([0.1, -0.2, 0.15]), np.array([40, -20, 10.0]), 0.02)
    X, px = seen(pose, m)
    start = exp([0.02, -0.01, 0.03]) @ R, pose[1] + [5, -4, 8]
    got, err, _ = solve_pose(CAM, X, px, start, m)
    assert err.max() < 1e-3 and volume_error(got, pose, X).max() < 1e-3
    still, _, _ = solve_pose(CAM, X, px, start, STILL)
    assert volume_error(still, pose, X).max() > 0.3


def test_a_far_point_does_not_fold_into_the_picture_and_rays_are_the_pixels_inverse():
    far = CAM.pixels(np.array([[900.0, 700, 300]]))
    assert (far < -1e5).all()
    v, u = np.mgrid[60:660:40, 60:900:40]
    px = np.stack([u.ravel(), v.ravel()], 1).astype(float)
    assert np.abs(CAM.pixels(np.c_[CAM.rays(px), np.ones(len(px))] * 250.0) - px).max() < 1e-6


def test_a_piece_is_found_where_it_moved_to_under_other_light():
    rng = np.random.default_rng(1)
    big = cv2.GaussianBlur(rng.uniform(0, 255, (500, 600)).astype(np.float32), (0, 0), 2.2)
    big = np.clip((big - big.mean()) * 5 + 120, 0, 255)
    shift = np.array([5.3, -3.7])
    # an exact shift, by the Fourier transform: OpenCV's warps round it to 1/32 px
    fy, fx = np.fft.fftfreq(500)[:, None], np.fft.fftfreq(600)[None]
    to = np.real(np.fft.ifft2(np.fft.fft2(big) * np.exp(-2j * np.pi * (fx * shift[0] + fy * shift[1]))))
    a, b = pyramid(big.astype(np.uint8)), pyramid(np.clip(to * 0.7 + 30, 0, 255).astype(np.uint8))
    uv = rng.uniform(60, 440, (80, 2))
    got, alike, _ = align(Pieces({0: a}, np.zeros(80, int), uv, np.tile(np.eye(2), (80, 1, 1))), b, uv)
    off = got - uv - shift
    assert np.abs(off.mean(0)).max() < 0.01 and off.std(0).max() < 0.03
    assert np.median(alike) > 0.98


def test_a_piece_far_from_where_it_is_expected_is_found_coarsely_and_not_where_nothing_may_be_seen():
    rng = np.random.default_rng(2)
    big = cv2.GaussianBlur(rng.uniform(0, 255, (500, 600)).astype(np.float32), (0, 0), 6)
    big = np.clip((big - big.mean()) * 12 + 120, 0, 255).astype(np.uint8)
    a, b = pyramid(big), pyramid(np.roll(big, (-24, 40), (0, 1)))
    uv = rng.uniform([60, 90], [500, 440], (30, 2))
    pieces, clear = Pieces({0: a}, np.zeros(30, int), uv, np.tile(np.eye(2), (30, 1, 1))), np.full(big.shape, 255, np.uint8)
    maps, off = slide(pieces, b, uv, 2, 12, clear)
    best = np.array([np.unravel_index(m.argmax(), m.shape)[::-1] for m in maps]) - 12
    assert (np.abs(best - off - [10, -6]) < 1).all()
    assert (slide(pieces, b, uv, 2, 12, 0 * clear)[0] == 0).all()


def test_the_gyroscopes_axes_delay_and_bias_are_found():
    R_ci, bias, lag = exp([0.01, -0.02, 0.015]) @ NOMINAL, np.array([0.004, -0.003, 0.002]), 0.007
    rate = lambda t: np.stack([0.3 * np.sin(1.3 * t), 0.25 * np.sin(1.9 * t + 1), 0.2 * np.cos(0.8 * t)], -1)  # noqa: E731
    fine = np.arange(0, 12, 1e-3)
    q, R = [np.eye(3)], np.eye(3)
    for w in rate(fine[:-1] + 5e-4):
        R = exp(-w * 1e-3) @ R
        q.append(R)
    ts = np.arange(0, 12, 1 / 400)
    g = Gyro(np.c_[ts + lag, rate(ts) @ R_ci + bias])
    rms = g.calibrate(fine[500:11500:33], [q[i] for i in range(500, 11500, 33)])
    assert rms < 0.01
    assert abs(g.offset - lag) < 0.0006
    assert np.linalg.norm(log(g.R @ R_ci.T)) < 2e-3 and np.linalg.norm(g.bias - bias) < 2e-4
    assert np.linalg.norm(log(g.turn(3.0, 3.4) @ (q[3400] @ q[3000].T).T)) < 1e-3
    # the board turned by hand for half a second: the phone's gyroscope felt nothing of it
    moved = [q[i] @ exp([0, 0, np.radians(60) * np.clip((i - 6000) / 500, 0, 1)]) for i in range(500, 11500, 33)]
    g = Gyro(np.c_[ts + lag, rate(ts) @ R_ci + bias])
    g.calibrate(fine[500:11500:33], moved)
    assert abs(g.offset - lag) < 0.0006 and np.linalg.norm(g.bias - bias) < 5e-4


def test_the_adjustment_finds_poses_and_places_back():
    rng = np.random.default_rng(0)
    n, m = 150, 10
    X = rng.uniform([-150, -150, -60], [150, 150, 20], (n, 3))
    R = np.array([exp([0.3, 0.02 * i, 0.03 * i]) for i in range(m)])
    T = np.array([-r @ [-60 + 12.0 * i, 20, -350] for i, r in enumerate(R)])
    k, p = (a.ravel() for a in np.meshgrid(np.arange(m), np.arange(n), indexing="ij"))
    Y = np.einsum("nij,nj->ni", R[k], X[p]) + T[k]
    z, W, free, hold = Y[:, :2] / Y[:, 2:], np.repeat(np.eye(2)[None] * 4, m * n, 0), np.arange(3, m), np.repeat(np.eye(3)[None] * 1e-6, n, 0)
    R1, T1 = R.copy(), T.copy()
    R1[free], T1[free] = exp(rng.normal(0, 0.01, (len(free), 3))) @ R[free], T[free] + rng.normal(0, 3, (len(free), 3))
    turns = [(a - 1, a, R[a] @ R[a - 1].T, 1e6) for a in free]
    for tied in ((), turns):
        R2, T2, X2, _, e = adjust(CAM.f, R1, T1, free, X + rng.normal(0, 5, X.shape), hold, z, W, k, p, tied, iters=8)
        assert np.abs(X2 - X).max() < 1e-3 and np.abs(T2 - T).max() < 1e-3 and np.abs(R2 - R).max() < 1e-5 and e.max() < 1e-3


def test_the_error_is_what_a_scanned_point_would_be_off():
    pose = np.eye(3), np.array([0, 0, 400.0])
    P = np.array([[0.0, 0, 0], [100, 0, 0]])
    assert np.allclose(volume_error((np.eye(3), np.array([0.5, 0, 400])), pose, P), 0.5)
    turned = volume_error((exp([0, np.radians(0.1), 0]), pose[1]), pose, P)
    assert 0.1 < turned.max() < 0.2 and np.allclose(centre(pose), [0, 0, -400])


def shaken():
    """A hand's path: the pose at a time, and what a gyroscope and an accelerometer 25 mm from the lens, turned a little and biased, tell."""
    phase = np.random.default_rng(2).uniform(0, 6, (4, 3))

    def turn(t):
        return exp(0.35 * np.sin(1.3 * t + phase[0]) + 0.05 * np.sin(5 * t + phase[1])) @ exp([0.4, 0.1, -0.2])

    def lens(t):
        return np.array([150, 200, -300.0]) + 60 * np.sin(1.7 * t + phase[2]) + 8 * np.sin(8 * t + phase[3])

    lever, axes = np.array([-5.0, 22, -3]), exp(np.radians([0.6, -0.4, 0.9])) @ NOMINAL
    pose = lambda t: (turn(t), -turn(t) @ lens(t))  # noqa: E731
    sensor = lambda t: lens(t) + turn(t).T @ lever  # noqa: E731
    ts, h = np.arange(0, 24, 1 / 208), 1e-3
    down = 9810 * np.array([0.02, -0.01, 1]) / np.linalg.norm([0.02, -0.01, 1])
    felt = np.array([turn(t) @ ((sensor(t + h) - 2 * sensor(t) + sensor(t - h)) / h**2 - down) for t in ts]) + [120, -80, 60]
    rate = np.array([-log(turn(t + h) @ turn(t - h).T) / (2 * h) for t in ts])
    return pose, Gyro(np.c_[ts, rate @ NOMINAL], NOMINAL), np.c_[ts + 0.004, felt @ axes], axes, lever



def test_a_part_of_the_way_is_judged_where_it_was_told_and_where_it_was_laid():
    import parts

    # the way as it was, and as a part tells it that begins at 1 s, turned and moved, half a per cent too large
    true = [(R := exp([0.3, 0.02 * i, 0.01 * i]), -R @ np.array([100 + 4.0 * i, 200 + 30 * np.sin(i / 5), -400.0])) for i in range(60)]
    by = exp([0.01, -0.02, 0.03]), np.array([5.0, -8, 12])
    own = [(R @ by[0], t + R @ by[1]) for R, t in true]
    assert all(volume_error(parts.laid(p, by), q, np.eye(3) * 100).max() < 1e-9 for p, q in zip(own, true))
    out = [(i / 30, "apart", 1, own[i], true[i], 4.0) if i >= 30 else (i / 30, "map", 0, true[i], true[i], 4.0) if i < 20 else (i / 30, "lost", 0, None, true[i], 9.0) for i in range(60)]
    r = parts.judged(out, [(1.9, 1, by)], np.eye(3) * 100, 20 / 30)
    assert np.isclose(r["at_once"], 100 / 3) and np.isclose(r["after"], 500 / 6) and r["at_once_lost"] == 0 and np.isclose(r["after_lost"], 75)
    assert r["off_after"][2] < 1e-9 and (r["begun"], r["joined"], r["wrong"]) == (1, 1, 0) and abs(r["parts"][0]["size"]) < 1e-9
    r = parts.judged(out, [(1.9, 1, (by[0], by[1] + [9, 0, 0]))], np.eye(3) * 100, 20 / 30)
    assert r["wrong"] == 1 and parts.judged(out, [], np.eye(3) * 100, 20 / 30)["joined"] == 0
    a = np.array([centre(p) for p in true])
    assert np.isclose(parts.size_of(1.005 * a @ by[0] + 7, a), 1.005)


def test_the_accelerometers_place_is_found_and_it_carries_the_camera_through_a_second_without_pictures():
    pose, gyro, samples, axes, lever = shaken()
    times = np.arange(0.5, 20, 1 / 30)
    acc = Accelerometer(samples)
    acc.calibrate(gyro, times, *map(np.array, zip(*map(pose, times))))
    assert abs(acc.offset - 0.004) < 1.1e-3
    assert np.degrees(np.linalg.norm(log(acc.axes @ axes.T))) < 0.1 and np.abs(acc.lever - lever).max() < 1.5
    # eight seconds of poses teach it gravity, the bias and the speed; then a second of nothing
    inertia = Inertia(gyro, acc)
    inertia.start(pose(2.0), 2.0)
    for t in np.arange(2.0, 10, 1 / 30)[1:]:
        inertia.advance(t)
        inertia.correct(pose(t), fused(inertia.doubt(), np.eye(6) * 1e-4))
    inertia.advance(inertia.t + 1.0)
    off = np.linalg.norm(centre(inertia.pose()) - centre(pose(inertia.t)))
    assert off < 5 and off < 3 * np.sqrt(np.trace(inertia.doubt()[3:, 3:]))


FLAT = Camera(np.array([[729.0, 0, 480], [0, 729, 360], [0, 0, 1]]), np.zeros(5), 960, 720)


def table(cell=None):
    """A flat scene, 1600 mm wide, a pixel a mm, the board's zero at (600, 600): blots, or with `cell` a chequered print and nothing else."""
    if cell:
        v, u = np.mgrid[0:1600, 0:1600] // cell
        return np.where((u + v) % 2, 60, 190).astype(np.uint8)
    blots = cv2.GaussianBlur(np.random.default_rng(0).uniform(0, 255, (1600, 1600)).astype(np.float32), (0, 0), 3)
    return np.clip((blots - 128) * 8 + 128, 0, 255).astype(np.uint8)


def filmed(scene, pose, i, t, readout=0.0):
    """The picture at `t` of the camera that is at pose(t), its rows read one after another in `readout` s."""
    if not readout:
        R, T = pose(t)
        H = FLAT.K @ np.c_[R[:, :2], T] @ np.array([[1, 0, -600], [0, 1, -600], [0, 0, 1.0]])
        return Frame(i, cv2.warpPerspective(scene, H, (FLAT.w, FLAT.h)), t, 0.001, 0.0)
    v, u = np.mgrid[0 : FLAT.h, 0 : FLAT.w].astype(float)
    ray = np.stack([(u - 480) / 729, (v - 360) / 729, np.ones_like(u)], -1)
    R, T = map(np.array, zip(*(pose(t + readout * ((y + 0.5) / FLAT.h - 0.5)) for y in range(FLAT.h))))
    d, c = np.einsum("hwi,hij->hwj", ray, R), -np.einsum("hij,hi->hj", R, T)[:, None]
    X = (c - d * (c[..., 2:] / d[..., 2:]) + 600).astype(np.float32)
    return Frame(i, cv2.remap(scene, X[..., 0], X[..., 1], cv2.INTER_LINEAR), t, 0.001, readout)


def moving(pose, t, h=1e-3):
    """The camera's turn (rad/s, its own axes) and its lens's speed (mm/s, the board's)."""
    a, b = pose(t - h), pose(t + h)
    return -log(b[0] @ a[0].T) / (2 * h), (centre(b) - centre(a)) / (2 * h)


def follow(acc=lambda s: s, gyr=lambda s: s, spoil=lambda f, t: None, until=9.0, readout=0.0):
    """The tracker on the shaken path: poses given for 3 s, then none. `acc`, `gyr` change the sensors' samples, `spoil` a frame.
    The tracker, and [(t, the error in mm, or nan where no pose is told; the same of where it believes to be)]."""
    pose, gyro, samples, axes, lever = shaken()
    gyro = Gyro(gyr(gyro.s), NOMINAL)
    tr, scene, out = Tracker(FLAT, gyro, None, Accelerometer(acc(samples), axes, lever, 0.004)), table(), []
    volume = np.stack(np.meshgrid([0, 180, 360], [0, 225, 450], [0, -50, -100.0]), -1).reshape(-1, 3)
    for i, t in enumerate(np.arange(1.0, until, 1 / 30)):
        f, true = filmed(scene, pose, i, t, readout), pose(t)
        spoil(f, t)
        w, v = moving(pose, t)
        got = tr.step(f, (true, Motion(w, true[0] @ v, readout) if readout else STILL) if t < 4 else None).pose
        if t >= 4:
            out.append((t, volume_error(got, true, volume).max() if got else np.nan, volume_error(tr.pose, true, volume).max()))
    return tr, np.array(out).T


def without(a, b):
    """The samples but for those from a to b s."""
    return lambda s: s[(s[:, 0] < a) | (s[:, 0] > b)]


def hanging(a, b):
    """The samples, those from a to b s all as the first of them."""
    return lambda s: np.where(((s[:, 0] > a) & (s[:, 0] < b))[:, None] & [False, True, True, True], s[(s[:, 0] > a).argmax()], s)


def test_the_tracker_keeps_the_pose_when_a_sensor_stops_or_hangs():
    for acc, gyr in ((hanging(5, 99), lambda s: s), (without(5, 99), lambda s: s), (lambda s: s, hanging(5, 5.5)), (hanging(5, 5.5), hanging(5, 5.5))):
        _, (_, e, _) = follow(acc, gyr, until=6.5)
        assert np.isfinite(e).all() and e.max() < 0.6


def test_a_gyroscope_silent_for_half_a_second_costs_millimetres_through_the_shutter_and_only_then():
    for gyr in (hanging(5, 5.5), without(5, 5.5)):
        _, (t, e, _) = follow(gyr=gyr, readout=0.03, until=7.0)
        # as the sensors come back a frame may be refused: what they expect is still by the last bent pose
        assert np.isnan(e).sum() <= 1 and np.nanmax(e) < 7
        assert np.isfinite(e[t > 5.7]).all() and e[t > 5.7].max() < 1


def test_without_a_gyroscope_for_good_the_shutters_error_does_not_grow():
    for start in (0, 5):
        _, (t, e, _) = follow(gyr=without(start, 99), readout=0.03, until=9.0)
        assert np.isfinite(e).all() and e.max() < 7


def test_after_a_hole_the_sensors_carry_it_again_with_the_lenss_own_speed():
    pose = shaken()[0]
    for readout in (0.0, 0.03):
        tr, (t, e, _) = follow(without(5, 5.5), readout=readout, until=7.0)
        # in the hole the shutter is undone by the last speed, and the hand has another by then
        assert np.isfinite(e).all() and e[t > 5.6].max() < 0.8 and e.max() < 4
        # what the shutter of the next frame will be undone with, before its picture is looked at: a hand's speed changes by 15 mm/s in one
        t = tr.t + 1 / 30
        tr.expect(t)
        assert tr.carried and np.linalg.norm(tr.speed - moving(pose, t)[1]) < 6
        # and how it last turned, should the gyroscope fall silent next
        assert np.linalg.norm(tr.last_turn + moving(pose, tr.t - 1 / 30)[0]) < 0.1


def test_a_knock_just_before_the_board_goes_is_got_over():
    def knock(s):
        s = s.copy()
        s[(s[:, 0] > 3.8) & (s[:, 0] < 3.815), 1] += 5e4
        return s

    _, (t, e, _) = follow(knock, until=6.5)
    assert np.isnan(e).sum() < 3 and np.nanmax(e) < 0.9


def test_the_tracker_gives_no_pose_in_the_dark_and_is_back_at_once():
    def dark(f, t):
        if 5 <= t < 6:
            f.grey[:] = 90

    for readout in (0.0, 0.03):
        _, (t, e, _) = follow(spoil=dark, readout=readout, until=7.5)
        assert np.isnan(e[(t >= 5) & (t < 6)]).all()
        assert np.isfinite(e[t > 6.1]).all() and np.nanmax(e) < 0.8


def test_a_picture_shown_again_is_not_believed():
    kept = []

    def again(f, t):
        if 5 <= t < 5.5:
            kept.append(f.grey)
            f.grey = kept[0]

    _, (t, e, at) = follow(spoil=again, until=6.5)
    assert np.isnan(e[(t >= 5.2) & (t < 5.5)]).all() and np.nanmax(e) < 3
    assert np.isfinite(e[t > 5.6]).all() and at[t > 5.6].max() < 0.6


def test_a_pose_that_few_points_agree_with_is_followed_but_not_told():
    other = np.random.default_rng(5).integers(0, 255, (720, 960), np.uint8)

    def covered(f, t):
        # but for a window in the middle, and nothing tells the tracker so
        if 5 <= t < 5.3:
            seen = np.s_[200:430, 300:560]
            f.grey, was = other.copy(), f.grey
            f.grey[seen] = was[seen]

    tr, (t, e, at) = follow(spoil=covered, until=5.6)
    during = (t >= 5) & (t < 5.3)
    assert np.isnan(e[during]).all() and at[during].max() < 0.5 and tr.lost == 0
    assert np.isfinite(e[~during]).all()


def aside(scene, off=0):
    """A tracker that learnt `scene`, given the place `off` mm aside of the true one: what `alone` makes of it, and the true pose."""
    tr = Tracker(FLAT, None)
    for i in range(60):
        R = exp([0.3, 0, 0])
        pose = R, -R @ [100.0 + 3 * i, 200, -420]
        f = filmed(scene, lambda t: pose, i, i / 30)
        tr.step(f, (pose, STILL))
    known, out, cov = np.nonzero(tr.known())[0], Out(0, 0.0, None, LOST), np.diag([1e-6] * 3 + [900.0] * 3)
    pyr = pyramid(f.grey)
    got = tr.settle(f, pyr, known, (pose[0], pose[1] - pose[0] @ [off, 0, 0]), cov, out, True)
    assert got and len(known) > 100 and abs(np.linalg.norm(got[0][1] - pose[1]) - off) < 2
    return tr.alone(f, pyr, known, got, cov, out), pose


def test_a_place_is_not_taken_when_the_next_square_looks_the_same():
    assert aside(table(45))[0] is None
    assert aside(table())[0] is not None


def test_the_right_place_is_taken_though_a_place_two_squares_aside_was_found_first():
    # a print with things on it that do not repeat
    scene, blots = table(45), table()
    for y, x in np.random.default_rng(1).integers(0, 34, (100, 2)) * 45:
        scene[y : y + 45, x : x + 45] = blots[y : y + 45, x : x + 45]
    got, pose = aside(scene, 90)
    assert got and np.linalg.norm(got[0][1] - pose[1]) < 1


def test_points_seen_while_the_camera_only_turned_are_known_once_it_has_moved():
    tr, scene, c = Tracker(FLAT, None), table(), np.array([150.0, 200, -420])
    for i in range(110):
        R = exp([0, np.radians(0.5 * min(i, 40)), 0]) @ exp([0.3, 0, 0])
        pose = R, -R @ (c + [3.0 * max(i - 40, 0), 0, 0])
        tr.step(filmed(scene, lambda t: pose, i, i / 30), (pose, STILL))
    w = np.linalg.eigvalsh(tr.p.H)
    placed = (w[:, 1] > 1) & (w[:, 0] > 0.01) & (tr.p.pics >= 6)
    assert placed.sum() > 200 and tr.known()[placed].all()
