# Two phones in one scan

Two phones on one rigid mount, the line laser between them, both streaming to
one PC. The scan on the PC ([research/lines](../research/lines/README.md)) takes
one phone or two; with one nothing is different from before. The
[Scan Tool](../scantool/README.md) walks with one: its graphics cards take some 16
pictures a second, half of what one phone gives already, so a second would only
add a place 18 cm aside.

This is the design, the numbers it stands on, and the formats. **State: tried on
rendered scenes and with made-up phones only. No two phones have streamed
together with the strobe yet**: [the first try](#the-first-try-with-two-real-phones).

Words used here: the phones are **a** and **b**, seen from behind the scanner a
is on the left. The **rig** is both of them; its pose is the pose of a's camera.
A **flash** is one lighting of the LEDs with the laser, and everything two
frames share follows from having been lit by the same one.

## One flash, two shutters

A phone's rows open one after another. All of them are open at once only for
`T - gap - readout` of every frame period `T`; the flash has to come then
([strobe](../strobe/README.md)). The Galaxy A23 reads out in 29.65 ms, so at 30
frames a second that is 3.4 ms of 33.3. A second phone runs at a phase nobody
chose, and slides against the first by the difference of two crystals.

One flash serves both phones where the two stretches overlap by the pulse and by
what its moment may be off (0.4 ms either way; it wanders by 0.3 rms, and at most
by 0.65). `python strobe/two.py`: in how many of all phases that is so, %, for LEDs
of 0.3 ms / the laser of 2.5 ms:

| Readouts, ms | 30 fps | 24 fps | 20 fps | 16 fps | 15 fps | In any phase from |
|---|---|---|---|---|---|---|
| 29.65 + 29.65 (two A23) | 14 / 0 | 51 / 40 | 76 / 67 | 100 / 94 | 100 / 100 | 16 / 15 fps |
| 29.65 + 20 | 43 / 29 | 74 / 63 | 95 / 86 | 100 / 100 | 100 / 100 | 19 / 17 fps |
| 29.65 + 15 | 58 / 44 | 86 / 75 | 100 / 96 | 100 / 100 | 100 / 100 | 21 / 19 fps |
| 29.65 + 10 | 73 / 59 | 98 / 87 | 100 / 100 | 100 / 100 | 100 / 100 | 23 / 21 fps |
| 15 + 15 | 100 / 88 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 30 / 26 fps |

**So the two phones film slower, and need not be held in step.** Once the period
is longer than both readouts and twice the pulse, there is always a moment at
which every row of both is open. The app takes a frame rate and an exposure as
it is (`fps` and `exposure_ns` of `/stream/open`), so nothing in it changes. Two
phones at 15 give as many pictures a second as one at 30, and the PC has as much
to do.

What it costs:

- The room is exposed for 66 ms instead of 33: it has to be twice as dark.
- Between two frames the hand moves twice as far. What that does to the tracker:
  [below](#at-half-the-frame-rate).
- **The laser module of the prototype goes to sleep.** Its driver stays awake for
  41 ms without its supply and not for 64, and at 15 frames a second it is dark
  for 64. It gets a second, short pulse halfway between two flashes (`keep` in
  [strobe](../strobe/README.md#http)): the driver takes 1 ms to light, so a pulse
  shorter than that feeds it and shows no line. **That is reasoned from the
  measurements of 2026-12-27, not tried.** Otherwise 1 kΩ across its switch, or a
  module with a modulation input.
- 15 flashes a second are in the range that is worst for people with
  photosensitive epilepsy.

The ways not taken:

| | Why not |
|---|---|
| A flash for each phone in its own time | At an exposure as long as the frame every row is open at almost every moment, so each phone's flash is in the other's picture too, cut at some row: each frame is lit twice, up to half a period apart. Taking turns, every second flash, leaves the same cut in every second frame |
| Shifting one camera's phase | One frame with a longer exposure put between the others moves all that follow: [Google's software sync](https://github.com/google-research/libsoftwaresync) brings phones to 0.1 ms of each other in 3 s with 4 to 7 such frames ([Ansari et al. 2019](https://arxiv.org/abs/1812.09366)). It would give two A23 their 30 frames a second, with LEDs of 0.3 ms and a laser pulse of 1.5. Then the phases drift, up to 1.2 ms a minute, against a window of 3.4 ms: again every minute or so. It needs a change in the app, for the stills it takes during a stream have the stream's own exposure. Prepared for: the host knows both phases to a tenth of a millisecond. Left to the owner's decision |
| Opening one stream again and again until the phases happen to fit | At 24 frames a second 4 of 10 tries fit. Two phones of one model then stay so for minutes. Possible without a change in the app; not built |

### The clocks

Both phones exchange times with the strobe board all the time, as one does. The
board's clock is the one both are brought to. What the exchanges cannot show,
how much longer one way takes, the flash measured in each picture shows, first
for a, then for b. Two frames lit by one flash are of one moment, to the
microseconds the light takes to rise, however well the clocks are known: they
only have to say *which* flash it was, and flashes are 66 ms apart. So nothing
else ties the phones' clocks, and the gyroscopes' tie of the old two-phone
scanner is only a check.

## The second phone

What it has to have:

| | Why | How to see it |
|---|---|---|
| Manual exposure (`MANUAL_SENSOR`) | The exposure has to be as long as the frame, and the same all the time | `stream_refusal` is `null` |
| A gyroscope and an accelerometer | The pose between pictures, and where the board is hidden | `stream.imu.kinds` holds 1 and 2 |
| Android 10 or newer, arm64 | The app | it installs |
| A hardware encoder for 1440x1080 | The stream | `stream` is not `null` |
| A lens that does not float | 0.05 deg between the cameras are 1.2 mm of depth ([cad/two-phones](../cad/two-phones/README.md#what-a-small-movement-costs)) | no `"ois": true` in the stream's camera block: the optical stabilisation is off |
| A short readout, if there is a choice | The frame rate of both: the table above | measured by the flash (`easyscanner-host readout http://PHONE:8080 --strobe http://BOARD`), not what the phone reports: the A23 says 20.1 ms and takes 29.65 |

    python research/pair/phone_check.py http://PHONE:8080

with the app on the phone in hosted mode says each of them, and what frame rate
the pair gets. Before anything is installed, over USB:

    adb shell dumpsys media.camera | grep -aE "availableCapabilities|supportedHardwareLevel|timestampSource|MANUAL_SENSOR"
    adb shell dumpsys sensorservice | grep -aiE "gyroscope|accelerometer"

The two phones need not be of one model: each has its lens, its readout and its
exposure of its own. Of the two the old scanner was tried with the Galaxy A12 has
no gyroscope and does not do. The Galaxy M31 may: it takes no ISO by hand and
holds only what it has metered ([HOSTED.md](HOSTED.md#post-lock)), so it has to be
locked in the dark for its shutter to stay open. That is not tried with a flash.

**What to look for.** The slower readout of the two decides. An A23 beside a quick
phone still films at 17 to 21 frames a second; two quick ones, 15 ms or less each,
at 26 to 30, and one that also streams 60 frames with manual exposure is worth
most, to one phone alone too. The A23 streams 30 at most (31 to 120 are refused, at
640 px too; Android's constrained high-speed mode opens at 120 and gives 10,
2026-12-30). Whether a phone does 60:

    easyscanner-probe hosted http://PHONE:8080 --fps 60 --exposure-ns 16000000 --iso 200 --seconds 5

No list of readouts can be trusted. Published for Android phones at 30 frames a
second are 28.9 (Galaxy S20 FE), 32.3 (Pixel 5) and about 33 ms (Pixel 3);
under 15 ms there are only figures that users typed in, for phones of the Galaxy
S23's class. By their makers' own declaration a Pixel 6a and 7a have manual
exposure, times on the common clock and a gyroscope; their readout nobody
published. A second A23 is the sure choice, and the slowest.

## Rigid or free

Both phones on one mount is what is built. Two phones held apart, both in one
map, would see an object from two sides at once and need no mount. It would give
up what makes two better than one here: the fixed distance between the cameras
that is the size of everything, the laser's line seen by both, and one pose from
two pictures. Each phone would need a laser of its own or none. Worth having
later for the colour and for rooms, as two scans in one map; the frames, clocks
and flash above would serve it unchanged.

## What the second phone gives

In the order it is used. What each is worth is
[measured on rendered scenes](#measured).

1. **Its laser points in the same cloud**, of the same moment, by its own view of
   the same plane of light: what stands in one camera's shade is often in sight
   of the other.
2. **The line seen by both**, found in space without the laser's plane: that
   watches the plane and the mount all through the scan.
3. **One pose from two.** Each phone follows the scene by itself, and the rig's
   pose is taken from both. One that lost its way looks next where the other says
   it is.
4. **Colour from more sides**, and what is still missing counted for both.

Two that were thought of are not there: depth from the two pictures of one flash,
which added nothing, and the size of a scan without a board by the distance
between the cameras. [Why](#measured).

## The formats

### `pair.json`, the calibration: `easyscanner.pair.v1`

Beside the two phones' own files in a folder of the pair's own, `two/` in the
calibrations' folder. One phone's calibrations are not touched.

```
two/pair.json
two/guide.json        what the guide keeps: the brightness of each phone, which one is on the left
two/a/  live_intrinsics.json  laser_plane.json  boardless.json
two/b/  live_intrinsics.json  laser_plane.json  boardless.json
```

```json
{"schema": "easyscanner.pair.v1", "made_utc": "2026-12-30T12:00:00Z",
 "b_in_a": {"r": [[1, 0, 0], [0, 0.9135, 0.4067], [0, -0.4067, 0.9135]], "t_mm": [0.0, -176.1, 37.4]},
 "sure": {"turn_deg": 0.01, "shift_mm": 0.05}, "baseline_mm": 180.0,
 "laser": {"n": [0, -0.9781, 0.2079], "d": 90.0, "rms_mm": 0.1, "apart_deg": 0.02, "apart_mm": 0.05},
 "views": 120, "held_out_px": 0.3,
 "a": {"width": 1440, "height": 1080, "fx": 1094.0, "phone_number": 1},
 "b": {"width": 1440, "height": 1080, "fx": 1101.0, "phone_number": 2}}
```

| Key | |
|---|---|
| `b_in_a` | A point of b's camera frame in a's: `x_a = r · x_b + t_mm`. Camera frames as OpenCV's: x right, y down, z forward, of the picture as the sensor gives it. The phones stand upright on the mount and the sensor lies a quarter turn in them, so the line between the cameras runs along y of the pictures and the laser's line along x. Nothing may count on that: the numbers say it |
| `sure` | How well that is known, 1 sigma, all three directions together: twice the spread between parts of the film, for what the whole film shares does not show in it. It holds with the lenses beside it: whoever refines a lens has to loosen the mount too |
| `laser` | The one plane of light, `n · x = d` in a's camera frame, mm, fitted to both cameras' views of it. `two/a/laser_plane.json` and `two/b/laser_plane.json` are this plane in each camera's own frame (`d` may be negative). `apart_*`: how far apart the two were when each was fitted alone, in the middle of where the line was drawn |
| `views`, `held_out_px` | Flashes both saw the board in, and the corners' error (rms) in every fifth stretch of the film, which took no part |
| `a`, `b` | Whose calibration it is. Another size or another focal length than the files beside it: not used, and that is said |

### The capture: `easyscanner.pair_capture.v1`

```
<pair_id>/
  pair.json       what it is
  pair.jsonl      which flash lit which frame, and what happened
  a/  b/          each a capture (CAPTURE.md), whole without the other
  a.engine/  b.engine/
  joint/          what both gave together
```

`pair.json`:

```json
{"schema": "easyscanner.pair_capture.v1", "pair_id": "20261230-120000-5f1c2a", "started_utc": "…",
 "fps": 15, "eyes": [{"eye": "a", "capture": "a", "engine": "a.engine", "address": "…", "phone_number": 1, "readout_ns": 29650000},
                     {"eye": "b", "capture": "b", "engine": "b.engine", "address": "…", "phone_number": 2, "readout_ns": 29650000}],
 "rig": {"…": "the calibration above, or null"}}
```

`pair.jsonl`, a JSON object a line, each with `t_host_us`, this PC's clock:

| `k` | |
|---|---|
| `flash` | `eye`, `ts_ns` (its camera's clock), `n`: the number of the flash that lit it, the same for both phones' frames of one moment; `t_ns`: that moment on a's camera clock. Only frames whose flash is known |
| `frame` | `eye`, `ts_ns`, `t_ns`: a frame without a known flash, and the middle of its exposure on a's camera clock |
| `strobe` | `what` it did: `measured` or `not measured` (of one `eye`); `running` with `by` (`"ab"`, `"a"`, `"b"`), `period_ns`, `overlap_ms`, `trim_us` and `lit` of a and of b, and the `laser` (`every`, `phase`, counted by `n`), and `not_joined`: why the two go each by itself (the room outshines the LEDs, or none is lit: then the frames of one flash are not of one moment), or `null`; `outshone` (of one `eye`): [as with one phone](STREAM.md), with the `not_joined` that comes of it; `moved`: the flash went to the shutters' other overlap; `no keep`: the board cannot keep the laser's driver awake |
| `gone`, `back` | `eye`, `why`: a phone dropped out, or is there again; `t_ns`: the latest flash before it |
| `cmd` | `name`, `arg`: a command given to both engines |

`joint/joint.jsonl`, a line for each flash of the scan: `n`, `t_ns`, `by` (`"ab"`, `"a"`, `"b"` or `null`: whose
pose it is), `how` (`[a's, b's]`: `board`, `map`, …, `null` without a frame), `r`, `t` (the rig's pose, board to a's camera, in the
engine's board frame), `apart_mm` and `apart_deg` (how far b's pose carried over is from a's), `points` (`[a, b]`), `line`
(what the line seen by both says of the laser's plane: `points`, `off_mm`; `null` unless both saw one, `points` 0 where it
does not agree with itself), `depths` (points found by stereo; `null` where they were not looked for, which is in four of five).
A frame later than two flashes joins the scan without a line of its own. `joint/sessions/<id>/` holds `scan_adjusted.ply`,
`scan_adjusted_laser.ply` and `adjust.json` as one phone's scan has them ([CAPTURE.md](CAPTURE.md)), `joint/exports/` an
export's clouds. **`scan_adjusted_laser.ply`, the laser's plane fitted too, is a pair's file to use**: [why](#the-plane-of-light).

`a.engine/` and `b.engine/` hold a copy of each phone's `boardless.json` where the run had `--boardless`, so that a capture
replays without the calibrations' folder. `joint/` is there only when `two/pair.json` was. `n` can jump after a pause of the
flashes; it never goes back.

The rest of the tools read `a` and `b` as the captures they are.

## The plane of light

On the mount the light meets each camera's line of sight at 12 to 14 deg only, so
a plane 1 mm off puts the surface 5 mm off along the sight. A plane 0.08 deg and
0.1 mm wrong, which a calibration may leave, moved the surface of a made-up scan
by 1.9 mm. Fitted along with the poses it was 0.25 mm, the noise. Two cameras on
both sides of the light are what makes that fit firm: an error of the plane moves
a's points one way and b's the other.

The plane in `pair.json` is taken for both phones, whatever their own files hold;
where those say otherwise, that is said.

**Has anything moved?** (`watch.rs`) The line seen by both is found in space
without the plane, and texture seen by both tells whether the lines of sight still
meet. On made-up scans:

| | |
|---|---|
| Against the calibration it speaks when the scan would be wrong by | about 1.3 mm. A calibration good to 0.01 deg and 0.05 mm explains 0.3 already, and at most 1.0. b turned by 0.06 deg was told in 24 of 30 scans, by 0.08 in all |
| Against the scan's own first minute | 0.4 mm, some 50 s after a knock of 0.02 deg or 0.15 mm |
| False alarms | none in 200 scans of 150 s, half of them of a shiny part |

The line cannot tell a shifted plane from a b that came nearer to a, nor a plane
tilted ahead from a b turned in. The distance between the lenses nothing here can
tell: that is what the calibration is for.

## Inside the host

`easyscanner-host pair <phone a> <phone b> …` and `easyscanner-host replay-pair <pair capture>`. Code: `core/` is
`android/core/`.

| File | |
|---|---|
| `core/host/src/pair_strobe.rs` | One board for two streams: measures the flash for each, then finds the moment both shutters are open, and says which flash lit which frame |
| `core/host/src/pair.rs` | Two `Stream`s in one capture, the commands to both, a phone that drops out |
| `core/host/src/rig.rs` | The fixed pose between the cameras; one pose from two, each phone counting most where its camera sees best; whose it is when they contradict each other |
| `core/host/src/joint.rs` | What both saw of one flash joined, and given to the fit |
| `core/host/src/stereo.rs` | The line and the texture found in both pictures |
| `core/host/src/watch.rs` | Whether the laser's plane and the mount are still where the calibration has them |
| `core/host/src/readout.rs` | A camera's readout measured with the board, `easyscanner-host readout` |

Each phone's stream stays what it is with one phone: its own capture, engine and tracker. That is on purpose. Either can
go on alone, each capture is whole, and nothing of the one-phone path is another when there is no pair. What joins them
comes after each engine's result.

## At half the frame rate

Four recorded films of one phone, a flash and the laser in every frame, played
with every second frame taken out: [research/pair/half-rate.md](../research/pair/half-rate.md).

**15 frames a second cost the tracker nothing up to 200 mm/s and 40 deg/s**, the
limits up to which a scan takes points under a flash. The sensors carry the pose
from picture to picture: where a point is expected and where it is found are
0.33 px apart at 30 frames a second and 0.43 at 15.

| | 30 | 15 |
|---|---|---|
| Whole scan of a quick hand: frames without a pose | 0 | 0 |
| Error of the pose, median / 95 %, mm | 0.41 / 0.99 | 0.39 / 0.96 |
| Visits to one place apart after the fit, mm | 0.216 | 0.215 |
| Points to the model's surface, median, mm | 0.153 | 0.155 |
| Points a second, one phone | 2020 | 997 |
| Surface with a point within 1 mm, % | 96.8 | 93.4 |

- After a jerk of 450 mm/s the way was found again in 1.0 to 1.5 s instead of 0.5
  to 0.9. One place in one film.
- The engine's own gate, which works where the tracker does not (`--boardless`
  left out), accepts 16 % of the frames instead of 34. **A pair is to be scanned with `--boardless`.**
- With the print hidden it may be a little worse: 91.7 % of the frames within
  1.2 mm instead of 92.6 on one film, 72.5 instead of 77.8 on the other.
- At 10 frames a second the way was lost twice in a scan in which it never was at
  30 and 15. There is not much room below 15.

These are films of 30 frames with some taken out. None was made at 15, exposed
for twice as long.

## Measured

No two phones have filmed with one flash yet. What is here comes from rendered
films with a known truth ([research/pair](../research/pair/README.md)) and from
recorded films of one phone. Noise, lens, line and light are as in the recorded
films; what a render leaves out is said there.

**One round about a body on the board in 50 s, by the same hand**, through the
host as a live scan goes (`replay-pair`, `replay`):

| | Two phones at 15 | One phone at 30 | Two phones at 30 |
|---|---|---|---|
| Points in the fitted cloud | 67 819 | 68 017 | 153 728 |
| Off the body, median / 95 %, mm | 0.17 / 0.54 | 0.19 / 0.58 | 0.16 / 0.54 |
| Of what the laser reached, with a point within 1 / 2 mm | 48.7 / 59.5 % | 48.3 / 57.4 % | 65.1 / 73.0 % |
| Frames without a pose | 0 of 743 | 0 of 1314 | 0 of 1485 |
| The body off by the pose, median / 95 %, mm | 0.16 / 0.29 | 0.19 / 0.25 | 0.14 / 0.22 |

With the calibration as `calibrate.py` found it from a film of its own, in place
of the true one, the first column is the same: 0.17 / 0.53 mm, 48.9 / 59.8 %.

The model of that scan ([research/postscan](../research/postscan/README.md#two-phones), 10 minutes): all 737 flashes placed,
the mount found 0.025 deg and 0.05 mm from its calibration, the two phones' surfaces 0.005 mm apart, the colours of the two
matched. The laser had left 55 % of the surface to be guessed; the search by many views, where it did not reach, brought
that down to 27 %.

**The last column is what the way to [30 frames a second](#one-flash-two-shutters) is
worth**: two phones whose readouts are short enough (it was rendered with 10 ms
each), or two like the A23 with one camera's phase shifted, which needs a change
in the app.

**So two phones at 15 frames a second are no better than one at 30 where the hand
goes all round.** There is one line of light, and it passes half as often. What
the second phone does bring is what one camera cannot see from where the hand can
be ([research/postscan](../research/postscan/README.md#two-phones), by what is lit
and in sight):

| The way about a body with posts | One phone | Two | One at twice the frame rate |
|---|---|---|---|
| from one side | 47 % | 65 % | 48 % |
| a quarter round | 65 % | 74 % | 67 % |
| half round | 80 % | 84 % | 83 % |
| all round | 93 % | 98 % | 100 % |

And it brings places where little of the board is in sight: of frames that show a
phone 0 to 15 of its corners, 62 % could be placed by both together in the
post-scan, 20 % by one.

**The calibration**, from a rendered film of 60 s with the room's light a fifth of
the flash's: b's place 0.032 deg and 0.09 mm off, the distance between the cameras
0.05 mm, the plane 0.007 deg and 0.02 mm at 350 mm. In half that light 0.024 deg
and 0.05 mm: a darker room helps more than a longer film. It takes a minute.

What each part is worth:

| | |
|---|---|
| Both lines in one cloud | the table above: from one side, 18 % more of the body |
| One pose from two | the object off by 0.24 mm instead of 0.46 and 0.48 before the fit, 0.09 instead of 0.15 after it (made-up poses) |
| A lost way gets the other's | back with the next picture, where the gyroscope alone needed longer (made-up, one test) |
| The plane of light fitted from both | [0.25 mm instead of 1.9](#the-plane-of-light) where the calibration's was 0.08 deg off |
| Stereo of one flash's two pictures | nothing for the model: as much reached, the same error, for the poses are good to 0.02 mm there already. **Left out.** A search over many views where the laser missed did help, with one phone too (`--fill`): 19 to 16 % of a toy car's surface guessed |
| The size by the distance between the cameras, without a board | **Not built.** By calculation, from a calibration 0.024 deg and 0.05 mm off, as one was on a rendered film: 0.1 % at 350 mm, but 0.5 % at 2 m, about what the laser's plane gives a room today (of 23 recorded walks without a board half within 0.7 %, all but one within 2 %). It is worth having at a table; a room needs phones farther apart |
| Colour from both | one phone's white is brought to the other's within 1.3 % |

**Does the PC keep up?** Both streams of the rendered pair played at the camera's
pace, 15 frames a second each, decoded and followed at the same time in WSL with
7 processors: 94 % of the frames were taken, most of the others are where the
player opens the next file of the film, and the load was 1.6 processors. The
tracker took 5 ms a frame, 37 the longest. At 30 the player itself was too slow,
so that says nothing yet. Not in it: the network, the joint, the preview.

**With one phone nothing has changed.** A scan recorded on 2026-12-29 (4466
frames followed, 210 850 points) replayed by `main` and by this branch: every pose
and every cloud the same to the last bit; only the times it took differ.

**The point gate.** One phone's settings ask for 15 deg between the line of sight
and the light. On the mount it is 14 deg at 350 mm and less beyond, and with that
setting two thirds of the pair's points were thrown away. A pair takes 8 deg
(`pair.rs`). The one phone in the table above, rendered on the same mount, was given
the same: with 15 it had 11 709 points, 0.31 mm off. The laser beside a single real
phone stands farther off: there 8 instead of 15 deg brought 7 % more points and no more of
the surface (a recorded scan), so one phone's setting stays.

## The first try with two real phones

Each step can fail by itself and says something without the next. Stop where one
fails and keep its folder: a capture replays.

**Before.** The mount printed and put together
([cad/two-phones](../cad/two-phones/README.md)), nothing glued yet. The app on both
phones, both in hosted mode, each with a number of its own (Settings; it is shown
large). The strobe board's new firmware, sent twice
([strobe](../strobe/README.md#firmware)). A room that is really dark: the pictures
are exposed for twice as long as with one phone. Warn whoever is in it of the
flashes. The host built from this branch ([android/README.md](../android/README.md#the-host-on-a-pc)):
one from before knows no `pair`, so give the guide the new one with `--host`.

1. **Will the second phone do?**

       python research/pair/phone_check.py http://PHONE:8080

2. **Does the laser stay awake?** Without a camera. The first is expected to stay
   dark, the second to flicker:

       python strobe/strobe.py BOARD run --d 2500 --period-ns 66666667
       python strobe/strobe.py BOARD run --d 2500 --keep 500 --period-ns 66666667

   If the second is dark too, try `--keep 800`, then 1 kΩ across the laser's switch.
   If it shows a second, fainter line on something that moves, take less.
3. **How long does the second phone read out?** The phone still over the board, the
   lights off:

       easyscanner-host readout http://PHONE:8080 --strobe http://BOARD --lock

   The A23 should say 29.65 ms.
4. **Both at once**, a minute, nothing calibrated:

       easyscanner-host pair http://LEFT:8080 http://RIGHT:8080 --out DIR --calibrations DIR --strobe http://BOARD --lock --iso 200 --readout-ns 29650000 --readout-ns-b N --seconds 60

   It should say "flashing in step: both phones" and for how long every row of both
   is open. To look at: `frames` near 15 a second for each, few "skipped by the
   engine", no "the host fell behind"; and in the pictures of both no dark band at
   the top or the bottom.
5. **The guide**, "Two phones", "Calibrate and scan":

       python research/lines/strobed.py --phone http://LEFT:8080 --phone http://RIGHT:8080 --readout-ns-b N --strobe http://BOARD --config engine.json --out DIR --host HOST --open

   To write down from its last screen: the two cameras' errors (under 0.7 px), how
   far apart the laser's planes were (under 0.3 deg and 0.6 mm), the distance
   between the cameras (about 180 mm: measure it with a ruler too).
6. **The mount.** Calibrate once more without touching the phones, then once after
   shaking the scanner as a scan does. The three distances and angles say what the
   mount holds. Only then glue it.
7. **One thing, with two phones and with one**, one with known sizes and a slot or a
   step: once each, the same minute of movement. That is the comparison the
   rendered scenes cannot give.
8. **A phone that drops out**: switch the Wi-Fi of one off in the middle of a scan
   and on again after ten seconds. The scan goes on, the screen says both.

What only this can tell: whether the laser's driver takes the pulse that keeps it
awake; whether both phones film evenly at 15 frames a second when exposed for
66 ms, and with how much noise; whether Wi-Fi carries two streams; whether the PC
keeps up; how still the mount holds; and how much of the light of one flash
reaches both pictures.

## What was taken from the Normal Scanner

The Normal Scanner was an app of its own for the same idea: two phones on a
tube, a laser between them. It was never published. Its two phones streamed
together once (2026-11-26, a dark bench, no board in view); everything else of
it that takes two phones ran on synthetic data only. It is given up, and this is
what became of it.

| Taken | Where it is now |
|---|---|
| The handle, the two phone mounts with their hinge, the fasteners | `cad/two-phones/` |
| The ring markers' generator, the sticker sheet's, and the reasons for the code | [`markers/`](../markers/README.md) |
| One camera's pose in the other from the board (`stereo.py`) | `research/pair/calibrate.py`, as a first guess: averaged alone it leaves the distance between the cameras up to 0.5 mm wrong, so both cameras' corners are fitted together after it |
| The two clocks tied by the gyroscopes (`gyrosync.py`) | the same, as a check of the flashes' tie. It needs 20 s of turning for 0.1 ms |
| The two laser planes against each other (`PlaneCheck`) | the same, `apart_*`; and all through the scan in `stereo.rs` |
| A corner of one picture found in the other, both views in one pose (`vo.py`, `vosolve.py`) | `stereo.rs`, written anew: with one flash both frames are of one moment, and most of it was there because they were not |
| Two clocks, one motion and one laser seen by two phones, made up (`synth.py`, `synthscene.py`) | `research/pair/synth.py` |
| The order in which two phones are opened and closed (`live.py`) | `pair.rs`. There one phone failing ended both; here the other goes on |

| Left | Why |
|---|---|
| The pose without a board from the pair (`vo.py`, `vosolve.py` as programs) | The tracker here has a map, comes back after a loss, uses the accelerometer and has seen real films |
| The map of ring markers from two cameras in motion (`ringmap.py`) | Its reason, that the two cameras never expose together, goes away with one flash. 1460 lines that never saw a real film |
| Streaming, recording, sessions, clocks, the board's pose per frame | What is here came from it and went on |
| Cameras without manual exposure (`ae_lock`) | A strobe needs manual exposure |
| Two phones without a PC (`PEER.md`, `Peer*.kt`) | The PC does the work here |
| The marks beside the board that check a calibration, the bar along each axis of the print | `held_out_px` says nearly the same; the print's size is measured with the bar the boards have |

What it had learnt, and what holds here too:

- **A time between the two frames is an error of the size.** At 0.3 m/s frames
  taken as simultaneous that are half a frame apart are 5 mm wrong, 2.5 % of
  what holds the scale. One flash takes that away.
- **What is wrong the same way in every frame no frame shows**: the pose between
  the cameras, a lens. A pair turned 0.15 deg wrong gave sizes 0.7 % off, and
  every frame counted as good. Only the fit of all of them is then worse than
  the noise.
- **The laser's line has to be masked where texture is followed.** It moves with
  the phones and says that nothing moves.
- **The print is the measure of everything**, now also of the distance between
  the cameras. One 0.3 % too large makes all that is scanned later 0.3 % wrong,
  with or without a board.
