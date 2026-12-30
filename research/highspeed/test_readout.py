"""readout.py on films made up here, whose readout is known. python test_readout.py"""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import readout

W, H = 320, 720


def film(folder, readout_ms, exposure_ms, period_ns, flash_us, seconds=4, ppm=40, ambient=0.02, bottom_first=False, mains=None, dark_s=0.0, seed=1):
    """A rolling shutter's film of a wall under a flash, or under a lamp on the mains: 120 frames a second, some of them lost,
    the board's clock `ppm` off the phone's."""
    rng = np.random.default_rng(seed)
    frame = 8.3333e-3
    t = np.arange(int(seconds / frame)) * frame
    t = np.delete(t, rng.choice(len(t), 5, replace=False))
    wall = (0.55 + 0.25 * np.sin(np.arange(H) / 40)) [:, None] * (0.8 + 0.2 * np.cos(np.arange(W) / 25))
    opens = np.arange(H) / H * readout_ms / 1e3
    if bottom_first:
        opens = opens[::-1]
    out = cv2.VideoWriter(str(folder / "made.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 120, (W, H))
    start = 5_000_000_000_000
    boot_minus_mono = 7_000_000_000
    lines = [{"k": "open", "boot_minus_mono_ns": boot_minus_mono}]
    ticks = np.linspace(0, exposure_ms / 1e3, 400)
    period = period_ns / 1e9 * (1 + ppm / 1e6)
    for x in t:
        o = x + opens
        if mains:
            light = (1 + 0.3 * np.sin(2 * np.pi * 2 * mains * (o[:, None] + ticks))).mean(1) * 0.5
        else:
            # flashes k begin at 1.234 ms + k * period
            k = np.floor((o - 1.234e-3) / period)[:, None] + np.arange(0, 3)
            f = 1.234e-3 + k * period
            light = np.clip(np.minimum(f + flash_us / 1e6, (o + exposure_ms / 1e3)[:, None]) - np.maximum(f, o[:, None]), 0, None).sum(1) / (flash_us / 1e6) * (x >= dark_s)
        im = 255 * np.clip(wall * (light[:, None] + ambient), 0, 1) ** (1 / 2.2) + rng.normal(0, 3, (H, W))
        out.write(cv2.merge([np.clip(im, 0, 255).astype(np.uint8)] * 3))
        ts = start + round(x * 1e9)
        lines += [{"k": "result", "ts_ns": ts, "exposure_ns": round(exposure_ms * 1e6)}, {"k": "encoded", "pts_us": (ts - boot_minus_mono) // 1000}]
    out.release()
    (folder / "made.jsonl").write_text("\n".join(map(json.dumps, lines)), encoding="utf8")
    return folder / "made.jsonl"


class Readout(unittest.TestCase):
    def measured(self, flash_us=500, **kw):
        period = 8_433_300
        with tempfile.TemporaryDirectory() as d:
            log = film(Path(d), period_ns=period, flash_us=flash_us, **kw)
            return readout.measure(log, period, flash_us)

    def check(self, flash_us=500, **kw):
        m, edges = self.measured(flash_us, **kw)
        self.assertAlmostEqual(m["readout_ms"], kw["readout_ms"], delta=0.05)
        self.assertAlmostEqual(m["exposure_ms"], kw["exposure_ms"], delta=0.08)
        self.assertAlmostEqual(m["window_ms"], kw["exposure_ms"] - kw["readout_ms"], delta=0.1)
        self.assertAlmostEqual(m["all_rows_lit"], m["all_rows_lit_expected"], delta=0.05)
        self.assertGreater(len(edges), 100)
        for r in m["readout_by_edges_ms"]:
            self.assertAlmostEqual(r, kw["readout_ms"], delta=0.1)
        return m

    def test_a_quick_readout_leaves_a_window(self):
        m = self.check(readout_ms=4.1, exposure_ms=8.2)
        self.assertEqual(m["first"], "top")
        self.assertAlmostEqual(m["longest_flash_ms"], 2.8, delta=0.1)

    def test_a_readout_as_long_as_the_frame_leaves_none(self):
        m = self.check(readout_ms=8.1, exposure_ms=8.2)
        self.assertEqual(m["longest_flash_ms"], 0)

    def test_an_exposure_shorter_than_the_readout(self):
        self.assertLess(self.check(readout_ms=7.0, exposure_ms=3.0)["window_ms"], 0)

    def test_the_bottom_row_first_and_a_short_flash(self):
        self.assertEqual(self.check(flash_us=300, readout_ms=5.5, exposure_ms=8.0, bottom_first=True)["first"], "bottom")

    def test_a_flash_that_begins_after_the_lock(self):
        self.check(readout_ms=4.1, exposure_ms=8.2, dark_s=1.5, seconds=5)

    def test_the_exposure_told_is_not_believed(self):
        with tempfile.TemporaryDirectory() as d:
            log = film(Path(d), readout_ms=4.1, exposure_ms=6.0, period_ns=8_433_300, flash_us=500)
            log.write_text(log.read_text(encoding="utf8").replace('"exposure_ns": 6000000', '"exposure_ns": 8000000'), encoding="utf8")
            m, _ = readout.measure(log, 8_433_300, 500)
        self.assertAlmostEqual(m["exposure_told_ms"], 8.0, delta=0.01)
        self.assertAlmostEqual(m["exposure_ms"], 6.0, delta=0.08)

    def test_a_lamp_on_the_mains(self):
        with tempfile.TemporaryDirectory() as d:
            log = film(Path(d), readout_ms=6.3, exposure_ms=8.2, period_ns=1, flash_us=1, mains=50.01)
            m, _ = readout.measure(log, mains=50)
        self.assertAlmostEqual(m["readout_ms"], 6.3, delta=0.1)


if __name__ == "__main__":
    unittest.main()
