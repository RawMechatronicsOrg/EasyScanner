# 120 frames a second: is there room for the flash?

The [strobe](../../strobe/README.md) lights a frame while all rows of the rolling
shutter are open, that is for the exposure less the readout. In the ordinary mode
of the test phone, a Galaxy A23, that is 33 ms less 29.65. Its main camera also has
Android's constrained high-speed mode, 1280x720 at 120 frames a second. There the
exposure is 8.3 ms at most, so it all hangs on the readout in that mode, and on
whether the exposure can be held at its longest while the flash gives the light.

A small app of its own tries that; the EasyScanner app is not touched.

**Result (2026-12-30): the A23 does not give an app 120 frames a second.** The
session opens without an error and films 10. The readout at 120 could not be
measured, and is not known.

| File | |
|---|---|
| `app/` | The app: one run of the camera for each `am start`, a film and every capture result as a line of JSON. No buttons, no network |
| `probe.py` | Installs it, runs it over adb, fetches and sums up a run |
| `readout.py` | The true readout, the true exposure and the window that is left, from a film lit by a creeping flash |
| `test_readout.py` | `readout.py` on films made up there |

```
sh android/gradlew -p research/highspeed/app assembleDebug     # JAVA_HOME, ANDROID_HOME set
python android/tools/phone.py down                             # the camera has to be free
python research/highspeed/probe.py install
python research/highspeed/probe.py run OUT --name auto
python android/tools/phone.py up                               # meters anew: then `profile`, if it had one
```

## What the camera makes of it

Galaxy A23 5G (SM-A236B), Android 14, the main camera, 1280x720 at a fixed 120, a dark
room, the phone warm (thermal state "moderate"), 2 to 8 s a run:

| Run | What came |
|---|---|
| Into the film alone | Two frames every 199.8 ms, stamped 8.33 ms apart: 10 a second |
| Into the film and the screen | The same |
| Into the film and a texture | The same |
| Film and screen, `--bare`: the request as the template makes it | The same |
| The rate's range 30 to 120, film alone | The camera service crashed, and was back within seconds. Once, not repeated |
| An ordinary session asked for 120 | 30 a second |

The driver's log says why. The sensor has four modes: 8160x6120 at 10, 4080x3060 and
4080x2296 at 30, 2032x1148 at 120. As the session is set up the driver chooses twice:
first the last one, rightly, then for the pipeline that runs the first one, at 10. It
does so before the first picture, so the light should have no part in it.

    FindBestSensorMode() SelectedMode W=2032, H=1148, FPS:120, NumBatchedFrames:0, modeIndex:3
    FindBestSensorMode() SelectedMode W=8160, H=6120, FPS:10, NumBatchedFrames:2, modeIndex:0

To see it: `adb logcat -d | grep FindBestSensorMode`. A run counts only if the second line
has the mode of 120, and the frames come 8.33 ms apart without gaps.

What the results told in the mode of 10 frames, so **not** a finding about 120:

- The reported skew is 32.48 ms, the frame 100 ms.
- Auto exposure in the dark took 8.333 ms, ISO 2432. Locked, both stayed for the 3.4 s that were left.
- By hand, 8 ms at ISO 400 and 2 ms at ISO 800 came back in the results as asked, against
  Android's reference. Whether the pictures were exposed so, a dark room does not show.
- The clock is `REALTIME`, as in the ordinary mode.

Not tried: Samsung's own request keys, by which its camera app may get the mode; a
bright room; the phone cold; another phone.

## The readout

For a phone that does run at 120. On the A23 there is nothing to measure as it stands.

`SENSOR_ROLLING_SHUTTER_SKEW` cannot be believed on this phone: in the ordinary mode
it says 20.09 ms where a flash shows 29.65. So it is measured as it was there, by a
short flash whose period is 0.1 ms longer than the frame's. It creeps through the
exposure, and row after row gets its light a little later.

**Not run**; `readout.py` is proven on made-up films only. It needs:

1. **The room dark**, monitors off, and the LEDs' supply on, the laser's off.
2. **The phone still**, on a stand or lying against something, looking at something
   plain and light that fills the picture, a wall or a sheet of paper from 0.3 to
   1 m, lit by the LEDs and not by their glare.
3. Whoever is in the room warned. At 119 flashes a second the light looks steady.

Then, with nothing else driving the board:

```
python android/tools/phone.py down
python research/highspeed/probe.py creep OUT --board BOARD
python research/highspeed/readout.py OUT/creep.jsonl --period-ns 8433333 --flash-us 300 --edges OUT/creep.csv
python android/tools/phone.py up
```

`creep` films for 11 s. The exposure is locked in the dark after 1.5 s; 4 s after the
app's start the board gets `a=300&b=300&c=300&period_ns=8433333` for 5 s, asked again every
0.7 s, then `/stop`. So each LED is on for 0.3 ms of 8.43, 3.6 % of the time; `creep`
and the board both refuse more than 2.5 ms and 10 %. The laser gets nothing. If the
picture is too dark or burnt out, `--flash-us` 200 to 800.

`readout.py` says:

| | |
|---|---|
| `readout_ms`, `first` | From the first row to the last, and which one that is. From the phase of the flash's period in each row, so it holds whatever the exposure is |
| `readout_by_edges_ms` | The same from the light's edges, frame by frame: a check |
| `exposure_ms` | How long a row is truly open, beside what the camera told |
| `window_ms` | The exposure less the readout: all rows are open. Below 0: never |
| `longest_flash_ms` | What may be flashed in it if the flash strays by 0.65 ms, the most seen over Wi-Fi |
| `all_rows_lit` | The share of the frames that the creeping flash lit from top to bottom, and what it should be by the window: a check that needs no fit |

A lamp that flickers with the mains can show the readout too, without the board:
`readout.py OUT/lamp.jsonl --mains 50`, if `swing` is well above the noise.
