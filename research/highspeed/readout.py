"""The camera's true readout from a film that a creeping flash lit (README.md, "The readout").

    python readout.py OUT/creep.jsonl --period-ns 8433333 --flash-us 500
    python readout.py OUT/lamp.jsonl --mains 50              no flash: a lamp that flickers at twice the mains' frequency

A row's light goes up and down with the flash's period P, as the frames and the flash drift past each other, and it does so later
from row to row by the readout of one row. So the phase of that period, row by row, is a straight line, and its slope is the readout,
whatever the exposure is. All frames folded on one period then show for how long a row is open. The edges of the light, frame by frame,
are a second way to the readout; with --edges they go into a file.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

WANDER_MS = 0.65  # how far the flash strays at most from where it should be, over Wi-Fi (strobe/README.md)


def film(log, columns=(0.1, 0.9), wide=1280):
    """(s, s x rows, the exposure told in ms): each frame's time by the camera's clock, and its rows' mean light, linear."""
    rows = [json.loads(l) for l in Path(log).read_text(encoding="utf8").splitlines()]
    results = {r["ts_ns"]: r for r in rows if r["k"] == "result"}
    ts = np.array(sorted(results))
    pts = np.array([r["pts_us"] for r in rows if r["k"] == "encoded"], np.int64) * 1000
    # the encoder's times are the camera's, or those of the clock that stops while the phone sleeps
    near = [np.abs(ts[None] - (pts[:, None] + o)) for o in (0, rows[0]["boot_minus_mono_ns"])]
    near = min(near, key=lambda d: np.median(d.min(1)))
    which, good = near.argmin(1), near.min(1) < 2e6
    linear = (np.arange(256) / 255.0) ** 2.2
    video, t, light = cv2.VideoCapture(str(Path(log).with_suffix(".mp4"))), [], []
    for i in range(len(pts)):
        ok, im = video.read()
        if not ok:
            break
        if good[i]:
            w = im.shape[1]
            t.append(ts[which[i]])
            light.append(linear[im[:, int(columns[0] * w):int(columns[1] * w), 1]].mean(1))
    video.release()
    if len(t) < 60:
        raise SystemExit(f"{log}: only {len(t)} frames with a time")
    told = [results[x].get("exposure_ns") for x in t]
    t = np.array(t)
    return (t - t[0]) / 1e9, np.array(light), float(np.median([x for x in told if x] or [np.nan])) / 1e6


def while_flashed(light):
    """The frames from the first that the flash lit to the last: it is switched on once the exposure is locked."""
    whole = light.mean(1)
    on = np.flatnonzero(whole > 0.5 * (np.percentile(whole, 95) + np.percentile(whole, 1)))
    return slice(on[0] + 2, on[-1] - 1) if on[0] > 2 or on[-1] < len(whole) - 3 else slice(None)


def swing(t, light, period):
    """Each row's part that comes and goes with `period`, as a complex number."""
    w = np.hanning(len(t) + 2)[1:-1]
    x = light - (w @ light) / w.sum()
    return (w * np.exp(-2j * np.pi * t / period)) @ x * 2 / w.sum()


def true_period(t, light, period, within):
    """The period that is in the film, near the one asked for: the board's clock is not the phone's."""
    for step in (within / 60, within / 1200):
        tries = period * (1 + np.arange(-60, 61) * step)
        power = [np.sum(np.abs(swing(t, light, p)) ** 2) for p in tries]
        i = int(np.clip(np.argmax(power), 1, len(tries) - 2))
        a, b, c = power[i - 1], power[i], power[i + 1]
        period = tries[i] + (tries[1] - tries[0]) * 0.5 * (a - c) / (a - 2 * b + c)
    return period


def by_phase(c, period):
    """s a row (above 0: the top one first), and by how much the rows stray from the straight line, s."""
    r, w = np.arange(len(c)), np.abs(c)
    phase = np.unwrap(np.angle(c))
    keep = w > 0.2 * np.median(w)
    for _ in range(3):
        k, b = np.polyfit(r[keep], phase[keep], 1, w=w[keep])
        off = phase - (k * r + b)
        keep = (w > 0.2 * np.median(w)) & (np.abs(off) < max(3 * np.std(off[keep]), 1e-3))
    return k * period / (2 * np.pi), np.std(off[keep]) * period / (2 * np.pi)


def lit(u, exposure, flash, at, period):
    """The part of a flash that a row takes which opens u before it."""
    x = (at - u) % period                       # from the row's opening to the flash
    whole = lambda x: np.clip(np.minimum(x + flash, exposure) - np.maximum(x, 0), 0, None)
    return (whole(x) + whole(x - period)) / flash


def by_fold(t, light, c, row_s, period, flash, told):
    """All frames on one period: (s a row is open, the light of each frame's rows from 0 to 1)."""
    u = (t[:, None] + np.arange(light.shape[1]) * row_s) % period
    even = (light - light.mean(0)) / np.maximum(np.abs(c), 1e-9)
    bins = 600
    i = (u / period * bins).astype(int) % bins
    mean = np.bincount(i.ravel(), even.ravel(), bins) / np.maximum(np.bincount(i.ravel(), minlength=bins), 1)
    mids, seen = (np.arange(bins) + 0.5) * period / bins, np.bincount(i.ravel(), minlength=bins) > 0
    best = None
    for e in {round(float(np.clip(x, 1.01 * flash, 0.999 * period)), 5) for x in (np.nan_to_num(told), 0.35 * period, 0.6 * period, 0.85 * period)}:
        for at in np.arange(6) / 6 * period:
            f = lambda q: (q[2] * lit(mids, q[0], flash, q[1], period) + q[3] - mean)[seen]
            s = least_squares(f, [e, at, np.ptp(mean), mean.min()], x_scale=[1e-4, 1e-4, 1, 1], loss="soft_l1", f_scale=0.1,
                              bounds=([flash, -period, 0, -np.inf], [period, 2 * period, np.inf, np.inf]))
            if best is None or s.cost < best.cost:
                best = s
    exposure, _, high, low = best.x
    return exposure, (even - low) / high


def by_edges(t, level, row_s, period, dark):
    """The edges of the light: (frame, row, +1 where it is lit below the edge or -1) of each, and the readout of one row they give.
    `dark`: the light of a row between two openings, not 0 where the flash is longer than the shutter is shut."""
    smooth = cv2.blur(level.astype(np.float32), (9, 1))
    edges = []
    for n, x in enumerate(smooth > (1 + dark) / 2):
        for r in np.flatnonzero(x[1:] != x[:-1]):
            edges.append((n, r + 1, 1 if x[r + 1] else -1))
    e = np.array(edges)
    each = []
    for kind in (1, -1):
        g = e[e[:, 2] == kind] if len(e) else e
        if len(g) < 30:
            continue
        # an edge is where t + row * row_s stands at a fixed place of the period
        u = t[g[:, 0]] + g[:, 1] * row_s
        a = np.angle(np.mean(np.exp(2j * np.pi * u / period)))
        k = np.round(u / period - a / (2 * np.pi))
        y = k * period - t[g[:, 0]]
        keep = np.ones(len(g), bool)
        for _ in range(4):
            fit = np.polyfit(g[keep, 1], y[keep], 1)
            off = y - np.polyval(fit, g[:, 1])
            keep = np.abs(off) < max(3 * np.std(off[keep]), 2e-5)
        each.append(fit[0])
    return edges, each


def measure(log, period_ns=None, flash_us=None, mains=None, columns=(0.1, 0.9)):
    t, light, told = film(log, columns)
    if not mains:
        span = while_flashed(light)
        t, light = t[span], light[span]
    rows = light.shape[1]
    asked = 1 / (2 * mains) if mains else period_ns / 1e9
    period = true_period(t, light, asked, 4e-3 if mains else 4e-4)
    c = swing(t, light, period)
    row_s, off = by_phase(c, period)
    out = {
        "frames": len(t), "rows": rows, "frame_ms": float(np.median(np.diff(t))) * 1e3, "period_ms": period * 1e3,
        "swing": float(np.median(np.abs(c) / light.mean(0))),
        "readout_ms": abs(row_s) * rows * 1e3, "first": "top" if row_s > 0 else "bottom", "rows_off_ms": off * 1e3, "exposure_told_ms": told,
    }
    if mains:
        return out, []
    flash = flash_us / 1e6
    exposure, level = by_fold(t, light, c, row_s, period, flash, told / 1e3)
    edges, each = by_edges(t, level, row_s, period, max(0.0, 1 - (period - exposure) / flash))
    window = exposure * 1e3 - out["readout_ms"]
    out |= {
        "readout_by_edges_ms": [abs(k) * rows * 1e3 for k in each], "exposure_ms": exposure * 1e3, "window_ms": window,
        "longest_flash_ms": max(0.0, window - 2 * WANDER_MS),
        "all_rows_lit": float(np.mean(cv2.blur(level.astype(np.float32), (9, 1)).min(1) > 0.9)),
        "all_rows_lit_expected": max(0.0, (window - flash_us / 1e3) / (period * 1e3)),
    }
    return out, edges


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", type=Path, help="NAME.jsonl of probe.py, NAME.mp4 beside it")
    p.add_argument("--period-ns", type=int, help="the flash's, as the board was told it")
    p.add_argument("--flash-us", type=float, help="how long it was")
    p.add_argument("--mains", type=float, help="Hz of the mains, 50 or 60: a lamp's flicker in place of the flash")
    p.add_argument("--columns", default="0.1,0.9", help="the part of the picture's width that is looked at")
    p.add_argument("--edges", type=Path, help="CSV of the light's edges, frame by frame")
    a = p.parse_args()
    if not a.mains and not (a.period_ns and a.flash_us):
        p.error("--period-ns and --flash-us, or --mains")
    out, edges = measure(a.log, a.period_ns, a.flash_us, a.mains, tuple(float(x) for x in a.columns.split(",")))
    if a.edges:
        a.edges.write_text("frame,row,lit_below\n" + "".join(f"{n},{r},{int(s > 0)}\n" for n, r, s in edges), encoding="utf8")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v] if isinstance(v, list) else v for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
