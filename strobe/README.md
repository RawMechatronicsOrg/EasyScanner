# Strobe: LEDs and the laser flashed in step with the camera

An ESP32 with four control outputs, three for LEDs and one for the line laser,
pulsed in step with a camera's frames. The switches that carry the loads are
not part of it.

A phone's rolling shutter opens its rows one after another, but for a few
milliseconds of a long exposure all of them are open at once. Light that comes
only then reaches every row at the same moment, as with a global shutter: the
picture is not sheared, and motion blurs it for the 2 ms of the flash instead
of the 33 ms of the exposure. The room has to be dim, as it is exposed for all
of the 33 ms.

![When the rows are open and when the LEDs and the laser fire](timing.svg)

The laser fires in every other frame. The frame without it is a clean
picture, and the difference of the two is the line alone. (Taking that
difference is not written: the engine looks for the line in the frames with
the laser, and only for the board in the others.)

**State (2026-12-27).** The firmware runs on an ESP32, the one of the old
laser projector. Through the board in `prototype/` it flashed five LEDs for
0.3, 1 and 2 ms and held the laser on. In step with a Galaxy A23 the LEDs lit
every row of 940 frames in a row ([below](#how-well-it-holds)). The laser in
every second frame does not work yet: [its module](#the-laser-module) is too
slow to start.

> **Flashing at 15 to 30 Hz can trigger a seizure in people with
> photosensitive epilepsy**, and it is unpleasant for everyone else. Warn
> whoever is in the room and keep the light out of your eyes. The laser is as
> dangerous flashing as steady.
>
> **15 Hz is worse than 30 for those people**: nobody who may have it may be in
> the room. The LEDs flash 15 times a second for some seconds at every start, while
> the flash's moment is measured; all the time with a short and a long flash in turn
> (`--two-flashes`) and with two phones; and more slowly still with both, or with
> light from several sides. The host warns of it, and the scan guide goes on only
> once somebody has said that nobody is at risk.

## Outputs

![The ESP32 and its connector](schematic.svg)

| J1 | ESP32 | For | Longest pulse | Most of the time |
|---|---|---|---|---|
| A | GPIO25 | LED | 2.5 ms | 10 % |
| B | GPIO26 | LED | 2.5 ms | 10 % |
| C | GPIO27 | LED | 2.5 ms | 10 % |
| D | GPIO33 | laser | none, may stay on | |
| GND | GND | | | |

High (3.3 V) is on. An output is low from reset on, and the 10 kΩ keep it low
while the ESP32 starts, is being programmed or is not there. Should the
firmware crash, it switches the outputs off before it restarts. The 220 Ω save the
pin from a short: 3.2 V with nothing to drive, 2.2 V at 5 mA.

What to put behind it:

- **It turns on fully from 3 V.** Of MOSFETs an AO3400 does. An IRLZ44N is
  specified from 4 V: right behind a gate driver, a gamble straight on the
  output. An IRF520 or IRFZ44N, common on cheap modules, wants 10 V.
- **High is on.** A switch that inverts lights its LED whenever the ESP32 is
  not there to say otherwise.
- **It is quick**: tens of microseconds, as an optocoupler is. No relay, and no
  LED driver that takes milliseconds to start.
- **The LED has something that sets its current**, a resistor at the least.
- **GND of the loads' supply and of J1 are joined**, unless an optocoupler parts them.

The limits are the firmware's (menuconfig), and hold however often it is asked
for another train. Should it hang with an output high all the same, nothing here switches the LED off. For an LED driven beyond what it
bears steadily, give the switch a limit of its own.
[power-stage.md](power-stage.md) has one made of a single capacitor, in a
draft of a whole power stage with the light and the resistors calculated.

## First try

1. A small LED with 1 kΩ from A to GND: `run --a 2000` flickers faintly,
   `status` counts the pulses.
2. The same LED on D: `run --d steady` stays lit, and goes out two seconds
   after the tool is killed.
3. The switch and its load, from short pulses up: 500 µs, then 2000 µs.

## Firmware

ESP-IDF 6.0:

    cd firmware
    idf.py menuconfig          # EasyScanner strobe: the Wi-Fi network, the limits
    idf.py -p COM3 flash monitor

It prints its address. The password stays in `sdkconfig`, which git ignores.
From then on it is updated over Wi-Fi:

    curl --data-binary @build/easyscanner_strobe.bin http://192.168.0.50/ota
    curl http://192.168.0.50/ota        # what runs; "valid": it stays

All outputs go off first. An image that is not on the network within two
minutes, or crashes before, gives way to the one before it. So the first time
send it twice: a board that had another firmware would otherwise go back to
that one, whatever it does with these pins.

**The laser projector's board** (`LaseerProjector/firmware`, on the network as
`laser-projector`) has the same two slots and takes this firmware over Wi-Fi.
Its own check wants the name `laser_projector`: for the first time build a copy
with `project(laser_projector)` in `CMakeLists.txt`, then send the real one.
The way back is `POST /ota?project=laser_projector` with its image.
**Take the LEDs' 12 V off before that**: the projector's firmware has a PWM of
50 % on GPIO25 to 27 all the time, also with its motors off, and the LEDs
would stay on.

A board whose firmware is from before 2026-12-30 knows no cycles; the host says so
and goes on with one flash.

The logic's tests run on the PC: `sh firmware/host_tests/run.sh` (Linux or WSL).

Then, from the PC:

    python strobe.py 192.168.0.50 clock
    python strobe.py 192.168.0.50 run --a 500 --seconds 10

### By hand

`http://<board>/` is a stroboscope for output A: the rate from 1 to 60 Hz in
steps of 0.01, the length of a flash, start and stop. A new rate goes on from
the last flash. It stops two seconds after the page is closed.

Falling drops stand still in it when there is one flash for each drop. The eye
joins the flashes from ten or so a second on: a tap that drips two or three
times a second shows a drop that blinks in one place.

### HTTP

| Request | |
|---|---|
| `POST /strobe?period_ns=33321484&t0_us=…&a=2000&d=1500,250,2` | Runs a train of pulses in place of the one running |
| `POST /stop` | Everything off |
| `GET /strobe` | What runs, the pulses counted, `late_max_us`: the latest edge so far |
| `GET /` | The stroboscope by hand |
| `GET /ota` | The firmware that runs, its slot, and whether it stays |
| `POST /ota?project=…` | A new firmware, the body its image; `project` (default `easyscanner_strobe`) is the name it has to have |
| `GET /clock` | `t2_us`, `t3_us`, `boot`: the clock reference of [HOSTED.md](../docs/HOSTED.md#clock) |

- `t0_us` is the moment of frame 0 on the board's clock (default: now), `period_ns` one frame.
- `a`, `b`, `c` (LEDs) and `d` (laser): `width[,delay[,every[,phase]]]`, the
  first two in µs. The output fires on the frames `n` with `n % every == phase`.
  `d=steady` keeps the laser on.
- Up to eight widths with `|` between them are a cycle, `a=300|1200`: the first
  frame the output fires on has the first, the next one the second, and after the
  last comes the first again. `0` is a frame without a pulse. `delay` is the
  longest one's, and the middles of the others are where its middle is. Each
  pulse keeps within the limits, and so does the cycle as a whole.
  `"cycle": 8` in `GET /strobe` says that the firmware knows it.
- `keep` (µs, up to 2000, default 0) switches the laser's output on once more
  halfway between two of its pulses, for a [driver that goes to sleep](#the-laser-module).
  Only for a laser lit in every frame. `"keep": true` in `GET /strobe` says that the firmware knows it.
- `owner` (default 0) names who asks: another one is answered `409` until the
  train running has ended.
- `hold_ms` (default 2000, at most 10000): the board goes dark by itself this
  long after the request. Whoever drives it asks again in time.
- Nothing is on after the end of its train, whatever comes when.
- A new train waits for the pulse under way and begins half a frame after it at
  the earliest, so no frame is lit twice. A pulse of it that was due up to 1 ms
  before it came is on for what is left of it.
- `t0_us` within an hour of now.
- There is no login: anyone on the network can flash the LEDs, within the limits of the outputs, and can replace the firmware.

## In step with a phone

    python android/tools/phone.py live --build -- --strobe http://192.168.0.50 --iso 400 --readout-ns 29650000

or `easyscanner-host live <phone> … --strobe http://192.168.0.50`. The phone,
the board and the PC are on one network; the app on the phone must know the
stream's `clock` ([STREAM.md](../docs/STREAM.md#hosted-post-streamopen)).

- `--readout-ns` is how long the camera takes from its first row to its last.
  **The A23 reports 20.09 ms and takes 29.65**
  ([below](#the-cameras-readout)); without the option the flash misses rows at
  the top and at the bottom.
- The stream is exposed for 33 ms, unless `--exposure-ns` says other. **Give an
  `--iso`**: the camera is locked on the room's light, and in a dim room that
  is far too high for the flash.
- `--flash a=2000 --flash d=1500/2`: the pulses, in µs, and in every how many
  frames. By default all three LEDs for 2 ms in every frame and the laser for
  1.5 ms in every second one.
- For five seconds or so it reads the board's clock, then for two or three it
  measures the flash, the laser dark. Hold the phone still and let the LEDs
  light what it sees. `--no-measure` leaves the measuring out, and takes for
  granted that the LEDs light the frames.
- `--auto-flash` and `--two-flashes 4`:
  [how long the LEDs flash](#how-long-the-leds-flash) is found on the way.
- It says what it does: `the flash's moment measured 2 times: +0.8 ms from what
  the clocks say … lit for 1 ms the picture is at 90 of 255`, then `flashing in
  step`. `phone.py engine status` has it under `strobe`.
- With no LED yet, or in a room brighter than the flash, it says so and goes
  on: the laser is strobed all the same, and the engine takes the frames as
  exposed by the room. Hold the phone still then: the line belongs to the
  moment of its flash, the engine places it by the shutter, up to 10 ms off.
- One program drives a board at a time; a second one is refused.

### How it is done

`android/core/host/src/strobe.rs`. The camera's frames come at an even pace, so the next
ones are on the line through the last 300. The phone asks the board for its
time ten times a second, so the frames' times are known on the board's clock;
the PC's clock is not used, which in WSL is wrong by percents. Twice a second
the board is told again when a frame is and how long one lasts, and flashes by
its own clock in between.

What the exchanges cannot show, how much longer one way takes than the other
and how late the LED lights, the picture does. Flashed in the middle of the
readout, the frame is lit down to the row that was just opening. The row says
when the flash was, to a tenth of a millisecond or so. This is measured
until two times in a row agree to 0.4 ms, four times at most.

The engine is told of the flash and the laser with each frame (`meta` in
[CAPTURE.md](../docs/CAPTURE.md)): the frame counts as taken at the flash's
moment, all rows at once, and blurred for 2 ms, not 33. It is told nothing of
a frame the board may have treated otherwise: right after a change, or when
the board has not answered.

### How long the LEDs flash

One length does not suit a scan. The light on a thing falls with the square of
its distance, and white paper gives back twenty times what black plastic does.
On the films of 2026-12-29 more than 2 % of the picture was burnt out in 28 to
50 % of the frames with a flash of 1.5 ms, and in 1 to 18 % with one of 0.3 ms.
The ISO cannot be changed while a stream is open, the flash can.

By default it stays as `--flash` says. `--auto-flash` regulates it:

- **Each picture says which flash would have suited it.** Its light grows in
  proportion to the flash, and the flash of every frame is known. The brightest
  2 % of the picture are to be at 180 of 255; 230 counts as burnt out (white is at
  235 in the A23's films). The
  laser's line and glints do not count: the picture is looked at in squares of
  32 pixels, each by its middle level.
- **The distance says it before the picture does.** What a picture asks for is
  kept per square of the distance of what the tracker sees (without a tracker,
  of the board). When the phone comes nearer, the flash gets shorter ahead of it.
- **Motion caps it.** The picture moves by a pixel at most (of 1280 across) while
  the flash is on, unless that takes one shorter than 0.3 ms.
- **Shorter at once, longer twice a second** and by no more than double each time.
  Differences under 13 % are left alone. A change may cost the one frame whose
  flash is due within a millisecond of it.
- **The room has to be as dark as before.** With a lamp on, the flash goes down to
  0.1 ms. How bright the room is without a flash is measured at the start; later two
  flashes of different lengths, one right after the other, show it, or a picture that
  is too bright by the shortest one. A frame that the room lit more than its flash did
  (as measured at the start: the flash not 3.6 times as much as the room) has a
  `flash_ns` of 0: it is exposed for as long as the shutter was open, and the tracker
  follows it as that; a black one it leaves out. The host says when that
  begins and ends. With one flash of a fixed length all frames go by what was measured
  at the start: a lamp switched on later is not noticed. Two lengths in turn notice it,
  while not everything is burnt out.

`--two-flashes 4` takes a short and a long flash in turn, the long one four times
as long: white things show in the one and black things in the other, and the
tracker and the laser use both. With `--auto-flash` the short one is regulated
as above, and the long one is up to four times as long, but burns out no more
than half of the picture. An LED is lit for 2.5 ms at most: where four times the
`--flash` is more, the short one begins with a quarter of that, and the host says so.
Read the warning at the top first. A laser asked for
in every second frame (`d=1500/2`) is then lit in two frames in a row and dark in
the next two, so that either flash comes with it and without it. (The module of
the prototype sleeps through that, [below](#the-laser-module): give it every frame.)

Every frame's record has `flash_ns`, the length the board was told for that very
frame; a frame in doubt has none ([CAPTURE.md](../docs/CAPTURE.md)).

Simulated: a phone that hands its frames over 0.1 s late and loses 3 % of them,
a board on its own clock, a scene of white to black things, 40 s each, the laser
in every frame (`android/core/host/src/flash_tests.rs`). Each cell: frames with
more than 2 % of the picture burnt out / the part of the picture that neither of
two frames in a row shows well (burnt out, or under 50 of 255, black being 16).

| | 1.5 ms | 0.3 ms | 0.3 and 1.2 ms in turn | `--auto-flash` | and `--two-flashes 4` |
|---|---|---|---|---|---|
| near, 18 cm | 100 % / 79 % | 0 / 0 | 50 % / 0 | 0 / 0 | 50 % / 0 |
| far, 90 cm | 0 / 7 % | 0 / 61 % | 0 / 12 % | 0 / 1 % | 0 / 1 % |
| a white cup before a dark room | 100 % / 15 % | 0 / 49 % | 50 % / 0 | 0 / 82 % | 50 % / 0 |
| from 70 to 20 cm in half a second, and back | 48 % / 29 % | 0 / 16 % | 22 % / 0 | 4 % / 3 % | 6 % / 1 % |
| the same, a third of the frames lost, holes of 0.7 s | 35 % / 20 % | 0 / 20 % | 15 % / 0 | 7 % / 11 % | 8 % / 6 % |
| the same, the board's answer up to 0.4 s late | 48 % / 29 % | 0 / 16 % | 22 % / 0 | 6 % / 6 % | 7 % / 3 % |

Of two flashes the long one burns the white things out, as it is meant to: hence
the 50 %. A cup in a dark room is what one flash cannot do.

- From a flash eight times too long it takes 0.4 s to one that suits, from one
  eight times too short 2.1 s.
- It costs next to nothing: 1.7 trains a second as before while the phone holds
  still, 2.3 in the quick approach, and 0.8 to 1.6 % of the frames in doubt where
  a fixed flash has 0.6 to 1.2. Only with late answers it is 16 %: a frame taken
  while the board has not said since when it runs the new length is told of none.
- Every frame told of a flash had exactly that one, in every row.

`easyscanner-host replay <capture> --flash` says the same of a recorded scan:
how much was burnt out and nearly black, and what `--auto-flash` would have asked
for. Five recorded scans:

| Film (2026-12-29) | Flash | > 2 % burnt out | `--auto-flash`, median (eight of ten) | > 2 % burnt out then, reckoned |
|---|---|---|---|---|
| a table, 4132 frames | 1.5 ms | 34 % | 0.86 ms (0.58 to 2.50) | 0 % |
| a table, 2117 frames | 1.5 ms | 30 % | 0.86 ms (0.54 to 1.09) | 0 % |
| a table, 5127 frames | 0.3 ms | 1 % | 0.29 ms (0.23 to 0.38) | 0 % |
| a table, 3707 frames | 0.3 ms | 1 % | 0.30 ms (0.26 to 0.38) | 0 % |
| a room, 8009 frames | 2 ms | 22 % | 1.95 ms (1.01 to 2.50) | 0 % |

The good scans were made with 0.3 ms, found by hand, and that is what it would
have asked for. It would have changed the flash 0.4 to 0.8 times a second. How a
picture would have looked is reckoned from the film: what is burnt out in it is
taken as only just so, and may have needed less. The last three rows are from
before white was known to be at 235 in these films; of the first two that changed
the median by 0.01 ms at most.

**Not tried with the board yet.** What to look at first:

1. Send the board the new firmware ([above](#firmware)); `GET /strobe` then has
   `"cycle":8`.
2. `python strobe.py 192.168.0.50 run --a "300|1200" --seconds 5`: a flicker of
   15 Hz.
3. `phone.py live -- --strobe … --flash a=300 --flash d=2500 --auto-flash`: hold
   the phone over white paper, come nearer, go away. `phone.py engine status` has
   the flash and the shares under `strobe.flash`; the picture should stay as bright.
4. The same with `--two-flashes 4`. Do the shares alternate? Does the tracker
   keep its points?

### Light from several sides

A surface lit from the side shows its relief: every scratch and every seam throws
a shadow, another one from each side. The cycle does that with what is there. Put
the LEDs in groups, each behind a switch of its own:

    A: around the lens    B: to the left    C: to the right
    --flash "a=900|0|900|0" --flash "b=0|900|0|0" --flash "c=0|0|0|900" --flash d=2500

- **Every second frame needs the light from the front.** The tracker finds its
  points by small pieces of earlier pictures. It does not mind a piece being
  brighter or of more contrast, but light from the side changes what it looks
  like: shadows move. Eight steps are room for the front in every second frame
  and four sides between.
- **More sides take more outputs.** `STROBE_CHANNELS` in `plan.h`, the pins and
  the limits in `outputs.c` and the names on the PC (`OUTPUTS` in `strobe.rs`)
  are all there is to change, for eight outputs at most.
- **What is not there yet**: the frame's record says how long its flash was, not
  which side it came from, and the tracker takes every frame alike. `--auto-flash`
  makes all of a cycle's flashes longer and shorter together, by the side that
  is the brightest.
- Each side flashes 7.5 times a second or less: the warning at the top holds all
  the more.

### The camera's readout

Measured on the A23 on 2026-12-27: a 0.5 ms flash with a period 0.1 ms longer
than the frame's creeps down the picture, and the speed of its edge over the
rows is the readout. 1080 rows took 29.72, 29.61 and 29.64 ms (exposures of 10
and 28 ms), top row first; `SENSOR_ROLLING_SHUTTER_SKEW` says 20.09 at the same
time. On another phone, held still before something plain in a dark room:

    easyscanner-host readout http://PHONE:8080 --strobe http://192.168.0.50 --lock

It flashes at two moments of the readout and measures the rows at which the light
ends (simulated to 0.07 ms, not run on a phone yet). By hand, as it was done here:
a stream without `--strobe`, meanwhile `strobe.py … run --a 500 --period-ns 33421484`.

The engine places every row of an unflashed frame by this number too, so
`--readout-ns` is for runs without a strobe as well. The phone's own engine
goes by what the camera reports.

### The laser module

The one on the prototype has a driver that starts slowly. Seen by the camera
(2026-12-27):

| The laser's signal | Its light |
|---|---|
| on after half a second off | 21 ms late |
| 26 ms in every second frame, or 20 ms in every frame | 1 ms late |
| 1.5 or 2.5 ms in every frame, after 0.3 s on | in every frame |
| 1.5, 2.5 or 12 ms in every second frame | none, also after 0.3 s on |

It goes out at once. So the driver stays awake for 41 ms without its supply,
not for 64. To try: 1 kΩ across the laser's switch, which should keep the
driver supplied with less than the laser needs to light; or a module with a
modulation input.

[Two phones](../docs/TWO_PHONES.md) film at 15 frames a second or so, and a
laser lit once a frame is then off for 64 ms: that module would sleep through
every flash. Since it lights 1 ms late even when awake, a signal of 0.5 ms should feed its
driver and give no light: `keep=500` sends one halfway between two flashes. **Not
tried with the module yet.** To see it, without a camera:

    python strobe.py 192.168.0.50 run --d 2500 --period-ns 66666667               # by the table: dark
    python strobe.py 192.168.0.50 run --d 2500 --keep 500 --period-ns 66666667    # it should flicker

A module that lights at once draws a second, faint line with it: leave `keep` out there.

### How well it holds

A 2 ms flash may be 0.7 ms early or late before a row misses some of it, one
of 1.5 ms 0.9 ms.

| | The flash from where it should be |
|---|---|
| Simulated, 40 runs of a minute: clocks up to 60 ppm apart, one way 1.4 ms longer, frames lost | at most 0.45 ms, measured; 1.1 ms in one run by the clocks alone |
| `live` against a stand-in phone and board, 10 s | at most 0.01 ms |
| The A23, 35 s over Wi-Fi, the board a program on the PC, its clock asked over USB | wanders by 0.13 ms rms, at most 0.28 ms; how far off as a whole only a flash in the picture can show |
| The A23 and the board, all over Wi-Fi, 30 s, read from the edge of the light in the picture | wanders by 0.3 ms rms, at most 0.65 ms |
| The same with 33 ms and `--readout-ns`, 31 s | no row of 940 frames under 98 % of its usual light |

Not known yet: what the camera's noise reduction makes of frames lit in turn
(it may carry the laser's line into the frame without it), and how the
exchanges fare between the phone and the ESP32. The PC gets the board's clock
in 8 ms at best and 21 ms as a rule (150 exchanges, 2026-12-27).

## Files

`strobe.py` drives the board, `values.py` calculates the timing and the power
stage, `draw.py` draws the pictures.
