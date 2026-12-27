"""The strobe circuit's numbers: resistors, capacitors, the camera's window, the light needed.

    python values.py                     the figures power-stage.md quotes
    python values.py --led 10.2 0.7      the resistor for an LED string of 10.2 V at 0.7 A

Volts, amperes, ohms, farads, seconds; image times in ms where the name says so.
"""
import argparse
import math

# the A23's camera: the frame period from recorded streams, the readout from a flash let creep over the rows
# (README.md, "The camera's readout"; the phone itself reports 20.088)
FRAME_MS, SKEW_MS = 33.3215, 29.65
F_NUMBER = 1.8

SUPPLY = 12.0
BANK_F = 2 * 2200e-6
ISOLATE_OHM = 4.7
SWITCH_OHM = 0.025 + 0.03  # IRLZ44N at 5 V on the gate, and the wiring
PULSE = 2.0e-3
PULSE_MAX = 2.5e-3  # firmware/main/Kconfig.projbuild

ONE_SHOT_F, ONE_SHOT_TOLERANCE, ONE_SHOT_OHM = 1.0e-6, 0.10, 10e3
GPIO_HIGH = 3.3
DRIVER_HIGH, DRIVER_LOW = 2.4, 0.8  # TC4427A: surely high above, surely low below


def bank(amps, width=PULSE, period=FRAME_MS * 1e-3):
    """The LED supply over a pulse train: volts at a pulse's start and end, amperes from the 12 V supply on average.
    The pulse is taken from the capacitors, which the supply refills through the isolating resistor."""
    tau = ISOLATE_OHM * BANK_F
    start = SUPPLY
    for _ in range(200):
        settled = SUPPLY - amps * ISOLATE_OHM
        end = settled + (start - settled) * math.exp(-width / tau)
        start = SUPPLY + (end - SUPPLY) * math.exp(-(period - width) / tau)
    return start, end, amps * width / period


def led_resistor(forward, amps):
    """The resistor in series with an LED string that drops `forward` volts at `amps`, and its watts in a pulse and on average."""
    start, end, _ = bank(amps)
    r = ((start + end) / 2 - forward) / amps - SWITCH_OHM
    return r, amps**2 * r, amps**2 * r * PULSE / (FRAME_MS * 1e-3)


def one_shot():
    """The pulse the input network surely lets through, and the longest it can: seconds."""
    tau = ONE_SHOT_F * ONE_SHOT_OHM
    return (1 - ONE_SHOT_TOLERANCE) * tau * math.log(GPIO_HIGH / DRIVER_HIGH), (1 + ONE_SHOT_TOLERANCE) * tau * math.log(GPIO_HIGH / DRIVER_LOW)


def window_ms(exposure_ms):
    """From the frame's timestamp: when every row is exposed at once, start and end."""
    return SKEW_MS, exposure_ms


def flash_lux(room_lux, exposure_ms, times=10.0, pulse_ms=PULSE * 1e3):
    """The flash that outshines the room `times` over in one exposure."""
    return times * room_lux * exposure_ms / pulse_ms


def iso_for(lux, pulse_ms=PULSE * 1e3):
    """The ISO that a flash of `lux` alone exposes a mid grey at (incident metering, C = 250)."""
    return F_NUMBER**2 * 250 / (lux * pulse_ms * 1e-3)


def lumens(lux, distance_m, beam_deg):
    """Into an even cone of `beam_deg` across: what gives `lux` at `distance_m`."""
    return lux * distance_m**2 * 2 * math.pi * (1 - math.cos(math.radians(beam_deg / 2)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--led", nargs=2, type=float, metavar=("VOLTS", "AMPS"))
    a = p.parse_args()
    if a.led:
        r, peak, mean = led_resistor(*a.led)
        start, end, supply = bank(a.led[1])
        if r <= 0.3:
            print(f"{a.led[0]} V at {a.led[1]} A leaves {r:.2f} ohm: too little to set the current from {SUPPLY:.0f} V")
            return
        print(f"resistor {r:.2f} ohm: {peak:.1f} W in the pulse, {mean:.2f} W on average; bank {start:.2f} to {end:.2f} V, supply {supply:.2f} A")
        return
    print("LED string        resistor   in pulse   average   supply")
    for name, v, i in (("3 x 3 W white, 0.7 A", 10.2, 0.7), ("2 x 3 W white, 1.0 A", 7.0, 1.0), ("12 V COB 10 W, 0.9 A", 9.9, 0.9)):
        r, peak, mean = led_resistor(v, i)
        print(f"{name:22}{r:5.2f} ohm {peak:7.1f} W {mean:7.2f} W {bank(i)[2]:7.3f} A")
    for i in (1.0, 2.0, 3.0):
        start, end, _ = bank(i)
        print(f"bank at {i:.0f} A for {PULSE * 1e3:.0f} ms: {start:.2f} to {end:.2f} V")
    lo, hi = one_shot()
    print(f"one-shot: surely passes {lo * 1e3:.2f} ms, never more than {hi * 1e3:.1f} ms")
    print(f"inrush: {SUPPLY / ISOLATE_OHM:.1f} A at most, {math.log(20) * ISOLATE_OHM * BANK_F * 1e3:.0f} ms to 95 %")
    for e in (30, 31, 32, 33):
        lo, hi = window_ms(e)
        print(f"exposure {e} ms: every row open {lo:.1f} to {hi:.1f} ms, a {PULSE * 1e3:.0f} ms pulse has +-{(hi - lo - PULSE * 1e3) / 2:.2f} ms")
    for room in (5, 20, 50, 300):
        lux = flash_lux(room, 33)
        print(f"room {room:3} lux at 33 ms: flash {lux:6.0f} lux, ISO {iso_for(lux):4.0f}, {lumens(lux, 0.35, 60):5.0f} lm in a 60 deg beam at 350 mm")


if __name__ == "__main__":
    main()
