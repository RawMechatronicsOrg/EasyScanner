# A power stage for the strobe

A draft for the outputs of [README.md](README.md): three LED strings from 12 V
and a 5 V laser module. Calculated, never built. Which LEDs are used is open, so
take from it what fits.

## The light it needs

The room is exposed for the whole 33 ms, the flash for 2 ms. For a flash ten
times as strong as the room, in a 60° beam 350 mm away (`python values.py`):

| Room | Flash | LED light |
|---|---|---|
| 5 lux, almost dark | 830 lux | 85 lm |
| 20 lux, one dim lamp | 3 300 lux | 340 lm |
| 50 lux | 8 250 lux | 850 lm |
| 300 lux, a lit room | 49 500 lux | 5 100 lm |

So: a dim room and 340 to 850 lm. These are estimates from textbook
exposure, not measurements.

## Circuit

![Circuit](power-stage.svg)

| Part | What | Note |
|---|---|---|
| U1 | ESP32-DevKitC | its outputs as in README.md; the 220 Ω there may stay |
| U2, U3 | TC4427A, dual MOSFET driver | 100 nF + 1 µF right at pins 6 and 3 |
| Q1–Q4 | IRLZ44N | |
| C3–C5 | 1 µF X7R or film, 10 % | the hardware limit, below |
| R2–R4, R14 | 10 kΩ | holds an output off while the ESP32 starts |
| R17 | 1 kΩ | spares U3 when USB is in and 12 V is not |
| R5–R7, R15 | 22 Ω | |
| R8–R10, R16 | 100 kΩ | |
| R11–R13 | sets the LED current | next section |
| D1–D4 | 1N5819 | D4 across the laser is optional |
| F2, R1 | 0.5 A resettable fuse, 4.7 Ω 5 W | keep the flashes and the 2.6 A of charging C1 and C2 out of the supply; F2 opens on a short, where R1 would take 30 W |
| C1, C2 | 2200 µF, 25 V, low ESR | one flash's charge |
| F1, D5 | 5 A resettable fuse, P6KE15A | reversed or excess voltage trips the fuse |
| S1 | switch | cuts the laser, whatever the firmware does |
| | HW-443 USB-PD trigger at 12 V, or any 12 V supply | not every charger offers 12 V: measure before connecting the rest |

### The LED resistor

Never leave it out: from 12 V an LED without one takes whatever the wires
allow. For a string that drops `V` volts at `A` amperes:

    python values.py --led V A

| LED | Resistor | Its power: in the pulse, on average |
|---|---|---|
| three 3 W white in series, 10.2 V at 0.7 A | 2.2 Ω | 1.1 W, 0.06 W |
| two 3 W white in series, 7.0 V at 1.0 A | 4.6 Ω, take 4.7 | 4.6 W, 0.28 W |
| 10 W "12 V" chip, 9.9 V at 0.9 A | 2.0 Ω | 1.6 W, 0.09 W |

The forward voltages are typical ones: measure yours or take the datasheet's.
Take 2 W resistors for the pulses. Start at the LED's rated current; more is
up to its datasheet's pulse curve. The IRLZ44N takes 55 V, so a 30 to 36 V
chip works too, on a supply of its own for +LED with C1 and C2 rated for it.

An LED *module* with a driver of its own does not belong here: most drivers
take milliseconds to start.

### The hardware limit

The LED outputs reach U2 and U3 through a capacitor, so a pin that hangs high
lights its LED for 16 ms at most, and then not again. A pulse up to 2.8 ms
always gets through; the firmware stops at 2.5 ms and a tenth of the time. The
thresholds (2.4 V, 0.8 V), the hysteresis that lets the input fall slowly, and
the −5 V it withstands are from the TC4427 datasheet; the A version is its
sibling with matched delays. The laser has no such capacitor: calibrating the
laser plane needs it steady.

### On an Orbiter-Simple board

It has U1–U3, Q1–Q4, F1, D1–D5 and their resistors already, under numbers of
its own: OUT A, B, C are the LEDs, OUT D the laser. Choose the board in menuconfig, then:

- rail jumpers JP12–JP14 at 12 V, JP15 (the laser) at 5 V; JP16, JP17, JP19
  and JP20 at "source GND, drain LOUT";
- F2, R1, C1 and C2 on a small board of their own: from OUT A's +12 V pin, the
  capacitors' minus to a GND pin of J6. Each LED string goes from there
  through its resistor to the other pin of its OUT;
- the hardware limit needs the trace from the ESP32 to the driver cut and the
  1 µF soldered across the cut. Without it only the firmware limits a pulse.

## First power-up

1. LEDs and laser unplugged. 12 V in: +12V and +LED read 12 V, all four gates 0 V.
2. USB in, firmware on, `run --a 500`. A meter on Q1's gate shows about
   0.2 V: 12 V for 0.5 of every 33 ms.
3. LED A with a **100 Ω resistor in place of R11**: it flickers faintly.
4. The real R11, still at 500 µs, then 2000 µs. After five minutes R11, Q1 and
   the LED are lukewarm at most.
5. The wire from GPIO25 to C3 moved to the ESP32's 3V3 pin: one short flash,
   then dark. This is the hardware limit working.
6. The laser: `run --d steady`, then `run --d 500,0,2`. If the module has a
   capacitor inside, the line glows on after its pulse; look at it with a
   photodiode or a second phone before trusting an "off" frame.
