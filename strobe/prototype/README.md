# The prototype's switches, on a board cut with a knife

The simplest power stage for the outputs of [the strobe](../README.md): five
10 W, 12 V LEDs in parallel behind one IRF540N, and the laser behind a small
NPN, with room for three capacitors beside the switch. For the bench; [power-stage.md](../power-stage.md) is the draft of a
proper one.

`board.pdf`, A4, to be printed at 100 %:

1. the copper side at 1:1, to be glued on and cut: 140 × 60 mm, 13 straight
   cuts, 12 islands, no jumper;
2. the parts' side;
3. the circuit, the parts and how to switch it on for the first time.

`print.pdf` has the two sides alone, both at 1:1.

`python board.py` draws them again, after checking the copper the cuts leave
against the circuit's list of nets (needs matplotlib and scipy).

## Why two transistors before the gate

The IRF540N wants 10 V on its gate, so the ESP32 cannot drive it. One NPN with
a pull-up to 12 V would, but it inverts: the LEDs would be lit whenever the
ESP32 is off, starting or being programmed. The second NPN turns that round:
no signal, no light. Calculated: on in about 14 µs, off in 1 µs. All the small
ones are BC337: 800 mA, enough for the gate's 0.12 A peak and for the laser. The
board takes any TO-92 NPN with its base in the middle.

## What it leaves out

- **Nothing sets the LEDs' current** but the LEDs and the supply. For a typical
  chip about 2 A each at 12 V, 1.1 A at 10.5 V: begin low and measure.
- **Nothing but the firmware limits a pulse.** If the ESP32 hangs with the
  output high, the LEDs stay lit.

State (2026-12-26): drawn and checked against the circuit, not built.
