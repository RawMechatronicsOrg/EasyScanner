"""The lens from the recordings themselves: the board seen from many sides at the one focus they were locked at.

A calibration kept on the phone may be of another focus, or rough, and a rough one is worth millimetres
where the board stands at the picture's edge."""

import cv2
import numpy as np

from geom import Camera


def fit(cam, views, most=90):
    """The camera anew from `views` [(X, px)], one per frame in turn: focal lengths, centre, k1 and k2.
    (Camera, rms px, views used), or None with too little to go by."""
    views = [(X, px) for X, px in views if len(X) >= 12]
    if len(views) < 25:
        return None
    # views unlike each other: each next one the farthest from all chosen, by where four parts of the board stand
    size = np.array([cam.w, cam.h], float)

    def place(v):
        X, px = v
        H, _ = cv2.findHomography(X[:, :2], px)
        if H is None:
            return np.full(8, np.nan)
        w, h = X[:, :2].max(0)
        q = np.array([[0.2 * w, 0.2 * h, 1], [0.8 * w, 0.2 * h, 1], [0.8 * w, 0.8 * h, 1], [0.2 * w, 0.8 * h, 1]]) @ H.T
        return ((q[:, :2] / q[:, 2:]) / size).ravel()

    at = np.array([place(v) for v in views])
    ok = np.isfinite(at).all(1)
    views, at = [v for v, o in zip(views, ok) if o], at[ok]
    pick, far = [0], np.linalg.norm(at - at[0], axis=1)
    while len(pick) < min(most, len(views)):
        pick.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(at - at[pick[-1]], axis=1))
    obj = [views[i][0].astype(np.float32).reshape(-1, 1, 3) for i in pick]
    img = [views[i][1].astype(np.float32).reshape(-1, 1, 2) for i in pick]
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    start = np.array([0.0, 0, 0, 0, 0])
    rms, K, d, *_ , per = cv2.calibrateCameraExtended(obj, img, (cam.w, cam.h), cam.K.copy(), start, flags=flags)
    # a view the others do not agree with (blurred, bent by the shutter) is left out once
    good = per.ravel() < 2.0 * np.median(per)
    if good.sum() >= 20 and not good.all():
        obj, img = [o for o, g in zip(obj, good) if g], [i for i, g in zip(img, good) if g]
        rms, K, d = cv2.calibrateCamera(obj, img, (cam.w, cam.h), K, d, flags=flags)[:3]
    return Camera(K, d.ravel()[:5], cam.w, cam.h), float(rms), len(obj)
