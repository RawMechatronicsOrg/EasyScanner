"""One flash for two rolling shutters: at which frame rates it reaches every row of both, whatever the two cameras' phases are.

    python two.py                       pairs of readouts, a table (docs/TWO_PHONES.md quotes it)
    python two.py --readouts 29.65 18   two phones of your own, ms

A camera's rows are all open for `T - GAP - readout` of every frame period `T`. Two cameras that nobody holds in step are `phase`
apart, anything from 0 to T, and drift. A flash serves both where these two stretches of time overlap by its length and by what its
moment may be off.
"""
import argparse

import numpy as np

GAP = 0.32         # ms between the end of a row's exposure and its next one: 33.0 of 33.32 ms on the A23
OFF = 0.4          # ms a flash may come early or late: it wanders by 0.3 rms, and at most by 0.65 (README.md, "How well it holds")
LED, LASER = 0.3, 2.5


def open_together(T, a, b, phase):
    """The longest stretch in which every row of both cameras is open, ms. `a`, `b`: their readouts."""
    wa, wb = T - GAP - a, T - GAP - b
    if min(wa, wb) <= 0:
        return np.zeros_like(phase)
    here = np.minimum(wa, phase + wb) - phase          # with the other's frame that begins `phase` later
    before = np.minimum(wa, phase + wb - T)            # with the one before that
    return np.clip(np.maximum(here, before), 0, None)


def share(fps, a, b, pulse, off=OFF):
    """(the share of all phases in which the pulse fits, the overlap in the worst phase)"""
    T = 1000 / fps
    o = open_together(T, a, b, np.linspace(0, T, 20001)[:-1])
    return (o >= pulse + 2 * off).mean(), o.min()


def fastest(a, b, pulse, off=OFF, most=30):
    """The highest whole frame rate at which the pulse fits in every phase."""
    return next((f for f in range(most, 4, -1) if share(f, a, b, pulse, off)[0] == 1), None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--readouts", type=float, nargs=2, metavar="MS")
    p.add_argument("--laser", type=float, default=LASER, help="the laser's pulse, ms")
    x = p.parse_args()
    pairs = [x.readouts] if x.readouts else [(29.65, 29.65), (29.65, 20), (29.65, 15), (29.65, 10), (15, 15), (10, 10)]
    rates = 30, 24, 20, 18, 16, 15, 14
    print(f"share of the phases in which one flash fits both, %: LEDs {LED} ms / laser {x.laser} ms\n")
    print("readouts, ms   " + "".join(f"{f'{f} fps':>13}" for f in rates) + "   in any phase from")
    for a, b in pairs:
        row = "".join(f"{f'{100 * share(f, a, b, LED)[0]:.0f} / {100 * share(f, a, b, x.laser)[0]:.0f}':>13}" for f in rates)
        print(f"{a:5.2f} + {b:5.2f}  {row}   {fastest(a, b, LED)} / {fastest(a, b, x.laser)} fps")
