"""Two phones on one mount (docs/TWO_PHONES.md): which frames one flash lit, where the one's camera is in the other's, and the
poses of both from the board, solved as one. The phones are 0 (a) and 1 (b) everywhere here; the rig's pose is that of a's camera."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse

import camera  # noqa: F401  (it puts research/ on the path)
from shared import charuco
from shared.film import objects
from shared.lens import project, slopes
from shared.space import exp, log, ortho, skew

EYES = "ab"
NOISE = 0.35  # px: how far a corner is found from where it is; what a calibration's own doubt is weighed against
FAR = 6.0  # px: corners further off on the median are not of this pose, whose start is off by the lens and the sheet's bend
LENS_TURN, LENS_SHIFT = np.radians(0.2), 0.5  # what another lens may do to the place of the two: it was found with the old one


class Rig:
    """x_a = r x_b + t, mm, and how sure that is: turn (rad), shift (mm), 1 sigma."""

    def __init__(self, r, t, turn=0.0, shift=0.0):
        self.r, self.t, self.turn, self.shift = np.asarray(r, float), np.asarray(t, float), float(turn), float(shift)

    @classmethod
    def of(cls, told):
        s = told.get("sure") or {}
        return cls(told["b_in_a"]["r"], told["b_in_a"]["t_mm"], np.radians(s.get("turn_deg") or 0.05), s.get("shift_mm") or 0.3)

    def camera(self, phone, R, t):
        """Each phone's own pose (world to camera) where the rig's is R, t. phone: (n,), 0 or 1."""
        b = np.asarray(phone)[:, None] == 1
        return np.where(b[..., None], self.r.T @ R, R), np.where(b, (t - self.t) @ self.r, t)

    def whole(self, phone, R, t):
        """The rig's pose where a phone's own is R, t."""
        b = np.asarray(phone)[:, None] == 1
        return np.where(b[..., None], self.r @ R, R), np.where(b, t @ self.r.T + self.t, t)

    def plane(self, phone, plane):
        """A plane n.x = d of a's frame in a phone's own."""
        return np.r_[plane[:3] @ self.r, plane[3] - plane[:3] @ self.t] if phone else np.asarray(plane, float)


def told(folder):
    """pair.json of a pair's capture, or None for one phone's."""
    p = Path(folder) / "pair.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def flashes(folder):
    """For each phone: {a frame's own time: (the number of the flash that lit it, that moment on a's clock)}"""
    out = {}, {}
    p = Path(folder) / "pair.jsonl"
    for r in objects(p) if p.is_file() else ():
        if r.get("k") == "flash":
            out[EYES.index(r["eye"])][r["ts_ns"]] = r["n"], r["t_ns"]
    return out


def _between(Ra, ta, Rb, tb):
    """The place of b in a from flashes both have a pose of: medians over them."""
    A = Ra @ Rb.transpose(0, 2, 1)
    r = A[0]
    for _ in range(5):
        r = exp(np.median([log(a @ r.T) for a in A], 0)) @ r
    return Rig(r, np.median(ta - tb @ r.T, 0))


def _one(P, uv, lens):
    """The ways one picture's few corners may be seen: a flat board leaves two."""
    K, k = np.array([[lens[0], 0, lens[2]], [0, lens[1], lens[3]], [0, 0, 1]]), lens[4:]
    ok, r, t, _ = cv2.solvePnPGeneric(P, uv.reshape(-1, 1, 2), K, k, flags=cv2.SOLVEPNP_IPPE)
    return [(cv2.Rodrigues(a)[0], b.ravel()) for a, b in zip(r, t)] if ok else []


def bundle(gi, ei, pi, uv, R, t, cams, rig, X0, lens, told=None, back=None):
    """shared/charuco.py's bundle for two cameras with one pose: the corners `pi` seen at `uv` by the phone `ei` in the flash `gi`.
    `lens`: whether the lenses are free; `told`: the Rig a calibration gave, held as well as it is sure of itself. -> R, t (the
    rig's), cams, rig, X, errors (n, 2; px)"""
    N, M, X, cams = len(R), len(X0), np.array(X0, float), np.array(cams, float)
    used = np.ones(len(gi)) if back is None else (~back).astype(float)
    b, r, s = ei == 1, rig.r.copy(), rig.t.copy()
    L, G = 24, 24 + 3 * M  # the lenses' 18 numbers and the rig's 6 come first

    def gather(at, a, n):
        by = sparse.csr_matrix((np.ones(len(at)), (at, np.arange(len(at)))), (n, len(at)))
        return (by @ a.reshape(len(a), -1)).reshape(n, *a.shape[1:])

    def seen():
        Yr = np.einsum("nij,nj->ni", R[gi], X[pi])
        Ya = Yr + t[gi]
        return Yr, Ya, np.where(b[:, None], (Ya - s) @ r, Ya)

    told, held = told or rig, np.zeros(6) if told is None else np.repeat([NOISE**2 / max(told.turn, 1e-7) ** 2, NOISE**2 / max(told.shift, 1e-5) ** 2], 3)
    prior = np.r_[np.full(18, 0.0 if lens else 1e18), held, np.full(3 * M, 0.1)]
    for it in range(24):
        Yr, Ya, Y = seen()
        px, JY, Jl = slopes(Y, cams[ei].T)
        e = px - uv
        n2 = (e**2).sum(1)
        w = used / (1 + n2 / (3.0 if it < 6 else 0.35) ** 2) ** 2 * ((it < 9) | (n2 < 2.5**2))
        JY = np.where(b[:, None, None], JY @ r.T, JY)  # by the point in a's frame
        Jp, JX = np.concatenate([-JY @ skew(Yr), JY], 2), JY @ R[gi]
        Jc = np.zeros((len(gi), 2, L))
        Jc[~b, :, :9], Jc[b, :, 9:18] = Jl[~b], Jl[b]
        Jc[b, :, 18:] = np.concatenate([JY @ skew(Ya - s), -JY], 2)[b]
        wJp, we = w[:, None, None] * Jp, w[:, None] * e
        Hpp, bp = gather(gi, Jp.transpose(0, 2, 1) @ wJp, N), gather(gi, np.einsum("nki,nk->ni", Jp, we), N)
        Hpg = np.zeros((N, 6, G))
        Hpg[:, :, :L] = gather(gi, wJp.transpose(0, 2, 1) @ Jc, N)
        Hpg[:, :, L:] = gather(gi * M + pi, wJp.transpose(0, 2, 1) @ JX, N * M).reshape(N, M, 6, 3).transpose(0, 2, 1, 3).reshape(N, 6, -1)
        H, g = np.zeros((G, G)), np.zeros(G)
        H[:L, :L], g[:L] = np.einsum("nki,n,nkj->ij", Jc, w, Jc), np.einsum("nki,nk->i", Jc, we)
        cX, XX = gather(pi, np.einsum("nki,n,nkj->nij", Jc, w, JX), M), gather(pi, np.einsum("nki,n,nkj->nij", JX, w, JX), M)
        g[L:] = gather(pi, np.einsum("nki,nk->ni", JX, we), M).ravel()
        for m in range(M):
            k = np.s_[L + 3 * m : L + 3 + 3 * m]
            H[:L, k], H[k, :L], H[k, k] = cX[m], cX[m].T, XX[m]
        inv = np.linalg.inv(Hpp + 1e-6 * (np.einsum("nii->ni", Hpp) + 1e-9)[:, :, None] * np.eye(6))
        H += np.diag(prior + 1e-9) - Hpg.reshape(-1, G).T @ (inv @ Hpg).reshape(-1, G)
        off = np.r_[np.zeros(18), log(r @ told.r.T), s - told.t, (X - X0).ravel()]
        g += prior * off - np.einsum("nia,nij,nj->a", Hpg, inv, bp)
        dg = -np.linalg.solve(H, g)
        dp = -np.einsum("nij,nj->ni", inv, bp + Hpg @ dg)
        R, t, cams, X = exp(dp[:, :3]) @ R, t + dp[:, 3:], cams + dg[:18].reshape(2, 9), X + dg[L:].reshape(-1, 3)
        r, s = exp(dg[18:21]) @ r, s + dg[21:24]
        if it > 12 and np.abs(dg[L:]).max() < 1e-4:
            break
    R, r = np.array([ortho(a) for a in R]), ortho(r)
    return R, t, cams, Rig(r, s), X, project(seen()[2], cams[ei].T) - uv


def solve(cap, X0, found, report, good):
    """The board in the pictures of both, solved as one: a flash both saw has one pose, one that a single phone saw the board in
    gives it to the other. `found`: what board.corners gave for each frame; `good`: px, a corner further off is none. -> frame
    (numbers in the capture), moment (which flash each is of), R, t (each one's own camera), fi, pi, e (the corners: the frame's
    place among these, the number, px off), cams, X, rig"""
    phone, flash = cap.phone, np.unique(cap.flash, return_inverse=True)[1].ravel()
    n = np.array([0 if s is None else len(s[0]) for s in found])
    R, t, has = np.zeros((len(cap), 3, 3)), np.zeros((len(cap), 3)), np.zeros(len(cap), bool)
    for k in (0, 1):
        f, Rk, tk, *_ = charuco.begin(X0, [s if p == k else None for s, p in zip(found, phone)], cap.lens[k])
        R[f], t[f], has[f] = Rk, tk, True
    at = np.full((2, flash.max() + 1), -1)
    at[phone[has], flash[has]] = np.where(has)[0]
    a, b = at[:, (at >= 0).all(0)]
    rig = cap.rig
    start = _between(R[a], t[a], R[b], t[b]) if len(a) >= 8 else rig
    if start is None and (phone == phone[0]).all():
        start = Rig(np.eye(3), np.zeros(3))  # the other gave no frame, and it does not matter
    if start is None:
        raise SystemExit(f"nothing tells where the two phones are to each other: no calibration, and {len(a)} flashes in which both saw the board. "
                         "Each of the two is a scan of its own, a and b in the folder")
    R, t = start.whole(phone, R, t)
    two = 0
    while True:
        got = _tied(cap, X0, found, report, good, flash, start, R, t, has, n)
        frame, _, _, _, fi, _, e, *_ = got
        # a flash given a wrong number ties two moments together: its pose fits one of the two pictures and nothing in the other
        many = np.bincount(fi, minlength=len(frame))
        fits = np.bincount(fi, np.linalg.norm(e, axis=1) < good, len(frame))
        wrong = frame[(many >= 8) & (fits < 0.4 * many)]
        wrong = wrong[has[wrong] & (np.bincount(flash)[flash[wrong]] > 1)]
        if not len(wrong):
            break
        flash[wrong] = flash.max() + 1 + np.arange(len(wrong))
        two += len(wrong)
    own = np.array([n[f] for f in frame])
    seen = np.array([np.bincount(phone[(flash == g) & (n >= charuco.FEWEST)], minlength=2) for g in np.unique(flash[frame])]) > 0
    report.update(flashes=len(seen), flashes_both_saw=int(seen.all(1).sum()), placed_by_the_other=int((own < charuco.FEWEST).sum()), flashes_that_were_two=two)
    return got


def _tied(cap, X0, found, report, good, flash, start, own_R, own_t, has, n):
    """`solve`, with every frame of the same number in `flash` given one pose. own_R, own_t: the rig's pose as each frame alone has
    it, where it `has` one; n: corners found in each."""
    phone, rig, G = cap.phone, cap.rig, flash.max() + 1

    def off(i, Rg, tg):
        """px, of the corners of the frame i from the rig's pose"""
        Ri, ti = (v[0] for v in start.camera(phone[i:i + 1], Rg[None], tg[None]))
        return np.linalg.norm(project(X0[found[i][0]] @ Ri.T + ti, cap.lens[phone[i]]) - found[i][1], axis=1)

    # the start of every flash: from the phone that saw more of the board
    R, t, most = np.zeros((G, 3, 3)), np.zeros((G, 3)), np.zeros(G, int)
    for i in np.where(has)[0][np.argsort(n[has], kind="stable")]:
        R[flash[i]], t[flash[i]], most[flash[i]] = own_R[i], own_t[i], n[i]
    each = [[] for _ in range(G)]
    for i in np.where(n > 0)[0]:
        each[flash[i]].append(i)
    for g in np.where((most == 0) & (np.bincount(flash, n, G) >= charuco.FEWEST))[0]:  # too little in either, enough in both
        tries = [tuple(v[0] for v in start.whole(phone[i:i + 1], *(v[None] for v in w))) for i in each[g] if n[i] >= 4
                 for w in _one(X0[found[i][0]], found[i][1], cap.lens[phone[i]])]
        errs = [np.median(np.concatenate([off(i, *w) for i in each[g]])) for w in tries]
        if errs and min(errs) < FAR:
            (R[g], t[g]), most[g] = tries[int(np.argmin(errs))], 1
    posed = most > 0
    use = [i for g in np.where(posed)[0] for i in each[g] if has[i] or np.median(off(i, R[g], t[g])) < FAR]
    if posed.sum() < 30:
        raise SystemExit(f"the board was found in {posed.sum()} flashes of {G}: too few for poses")
    frame = np.where(posed[flash])[0]
    moment = np.searchsorted(np.where(posed)[0], flash[frame])
    R, t = R[posed], t[posed]
    ei, pi, uv = np.repeat(phone[use], n[use]), np.concatenate([found[i][0] for i in use]).astype(int), np.concatenate([found[i][1] for i in use])
    fi = np.repeat(np.searchsorted(frame, use), n[use])
    gi = moment[fi]
    # are the lenses better left as they were calibrated? With others the rig is another too: it was found with these
    few = np.unique(np.linspace(0, len(R) - 1, 200).astype(int))
    sub = np.isin(gi, few)
    g2, back = np.searchsorted(few, gi[sub]), np.random.default_rng(1).random(sub.sum()) < 0.2
    loose = rig and Rig(rig.r, rig.t, np.hypot(rig.turn, LENS_TURN), np.hypot(rig.shift, LENS_SHIFT))
    kept, place = {}, {}
    for lens in (False, True):
        _, _, _, place[lens], _, e = bundle(g2, ei[sub], pi[sub], uv[sub], R[few], t[few], cap.lens, start, X0, lens, loose if lens else rig, back)
        kept[lens] = float(np.sqrt((np.minimum(np.linalg.norm(e[back], axis=1), good) ** 2).mean()))
    if rig:  # with the lenses it was told with: with others it is another
        report.update(mount_off_calibration=[float(np.degrees(np.linalg.norm(log(place[False].r @ rig.r.T)))), float(np.linalg.norm(place[False].t - rig.t))])
    lens = kept[True] < kept[False]
    R, t, cams, new, X, e = bundle(gi, ei, pi, uv, R, t, cap.lens, start, X0, lens, loose if lens else rig)
    R, t = new.camera(phone[frame], R[moment], t[moment])
    report.update(kept_back_px=kept[lens], kept_back_px_other=kept[not lens], lens="refined" if lens else "as calibrated")
    return frame, moment, R, t, fi, pi, e, cams, X, new
