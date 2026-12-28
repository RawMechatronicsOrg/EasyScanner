# The pose without the board

Research, not part of the app: how well the camera's pose can be had from the
scene's own texture once the board has given the scale. Python on a PC, on
recorded streams; what proves good is to be ported to `android/core/algo`.

The object and everything about it stand still; the phone moves.

## What is here

| File | |
|---|---|
| `record.py` | The recordings to judge it by: guides a person through five takes, in beeps, and checks each |
| `evaluate.py` | Runs the tracker on a recording with the board painted out, and measures it against the board's pose |
| `tracker.py`, `patches.py` | The base tracker |
| `gyro.py` | The gyroscope's axes, delay and bias from the board's poses; the turn between two times |
| `inertia.py` | The camera's place carried by the accelerometer: a Kalman filter, and the sensor's axes, lever and delay from the board's poses |
| `lens.py` | The camera's calibration from the recordings' own views of the board |
| `board.py`, `geom.py`, `sequence.py` | The reference pose, the rolling shutter, reading a capture |
| `synth.py` | Recordings with a known trajectory (GPU) |
| `test_boardless.py` | The parts on exactly known data |

```
python research/boardless/record.py                 # a phone on adb; about 10 minutes
python research/boardless/evaluate.py <capture> ...  # again, with other options
```

numpy and opencv-python (4.11 or later); `synth.py` needs torch, and a GPU to be quick.

## How the tracker works

1. **While the board gives poses** (the first 8 s of a take), pieces of the
   picture outside the board are found again in later frames and their places in
   space computed: a map in the board's frame, so in its millimetres.
2. **After that the board gives nothing.** The next pose is expected from the
   gyroscope (the turn between the two frames' middles) and the accelerometer
   (the shift): `inertia.py` keeps the speed, the accelerometer's bias and which
   way is down, learnt from the board's seconds, and says how well it knows the
   place. Each mapped point is looked for only within three sigma of that (3 to
   14 px), by its own piece of the first picture it was seen in, warped to the
   new view. Without an accelerometer the shift is the last velocity's.
3. The pose is fitted to what was found, each point through the row it was seen
   by (20 ms of rolling shutter), points that disagree weighing little, and to what
   the sensors expected, by their own doubt. A pose whose three sigma are over
   1.2 mm is called lost. Through frames without a pose the sensors go on.
4. New points are mapped from the poses found. Those the board mapped are never
   moved by them, so coming back over them takes the drift off.

No frame is searched whole, and no point is matched against all others. There
is no loop closing beyond step 4, no bundle adjustment, no way back once lost.

## Measured on synthetic recordings (2026-12-25)

960x720, 30 fps, 8 ms exposure, 20 ms shutter, noise; 30 s, the last 22 without
the board. The error is how far a point of the working volume would be put from
its place, the worst of 27 points, mm:

| Scene | Median | 95 % | Worst | Without the gyroscope (median, worst) |
|---|---|---|---|---|
| A scan, 7 deg/s and 37 mm/s | 0.12 | 0.21 | 0.29 | 0.68, 1.56 |
| The same 2.3 times as fast | 0.14 | 0.31 | 0.50 | 1.30, 3.64 |
| 420 mm away from the board and back | 0.15 | 0.34 | 0.58 | 0.54, 1.43 |
| A nearly plain table (12 % of the contrast) | 0.19 | 0.35 | 0.46 | |
| The board's own pose, for comparison | 0.18 | 0.37 | | |

Without the rolling shutter's model the first scene has 0.42, worst 0.99. The
gyroscope's use is mostly there: it says how the camera turned during the
readout, more than where to look.

The gyroscope's delay, found from the board's poses as if the shutter were
global, was 10 to 14 ms wrong; poses and delay found each from the other a few
times settle within 1 ms.

**These numbers are kind.** The lens is known exactly, nothing glares, the film
is not compressed, and the texture is everywhere.

**The lens decides.** With it 0.7 % too long, its centre 3.6 px and k1 0.03 off,
the board's own pose is 5.5 mm out and the tracker's with it. Against that board
the tracker is then within 0.9 mm (95 %) on the scan, but 3.5 mm on the take that
leaves the board: a board at the picture's edge gives another pose than one in the
middle. The A23's calibration of October is rough (0.62 px rms at 640x480), and its
distortion turns back before the picture's corners, where the last 0.6 % of the
pixels have no ray. So `--lens fit` calibrates the camera from the recordings
themselves, filmed at one locked focus: from the wrong lens above and two takes it
finds the rays to 0.7 px rms (5.5 before). One slow orbit alone is not enough
views; `record.py` uses all its takes.

About 60 ms a frame in Python on one core, 250 to 400 points.

## Measured on a strobed film (2026-12-28)

`judge.py` on the scan of 2026-12-27 (1440x1080, a flash lights every frame), 8 s of the board,
then none; the board's best pose is the judge. How far the next frame's place is put from where it is, by the
reference poses alone (px in the middle of the picture at 250 mm; the last column is the jerkiest 5 % of frames):

| Ahead | The last velocity: median, 95 % | The accelerometer: median, 95 % | At jerks, median |
|---|---|---|---|
| 1 frame | 1.3, 5.2 px | 0.4, 0.9 px | 6.3 against 0.7 px |
| 10 frames without a pose | 5.3, 30 mm | 1.0, 2.7 mm | 33 against 2.2 mm |
| 30 frames | 18, 127 mm | 5, 14 mm | 119 against 11 mm |

The tracker with it, all trials together (lost, and within 1.2 mm of all frames):

| Hidden, starts, seconds blind | Last velocity | and the gyroscope's calibration mended | and the accelerometer |
|---|---|---|---|
| the whole print, 7 starts, 12 s | 38.6 %, 45.2 % | 29.2 %, 56.7 % | 3.8 %, 81.1 % |
| the whole print, 7 other starts, 12 s | 26.5 %, 56.9 % | | 13.6 %, 67.1 % |
| the whole print, 6 starts, 20 s | 38.4 %, 46.8 % | | about 1 %, 72.6 % (before poses in doubt were called lost) |
| 80 % of the print, 7 starts, 12 s | 11.1 %, 74.2 % | | 0.1 %, 91.9 % (the same) |
| nothing, 7 starts, 12 s | 0 %, 99.0 % | 0 %, 99.4 % | 0 %, 99.5 % |

A trial's own number is worth little: a change that means nothing moves one by up to 45 %, the total of 14 by about 4.

What is left is the map's: in the first seconds without the board the pose drifts 1 to 2 mm while its few known
points give way to ones mapped from it, and then stays there. Where the known points lie on a line (the pencil
case's zipper) the pose turns about it. A start at which the camera stood still has no point known to 1 mm,
though it follows 300, and is lost at once.

**The board was turned on the table from 129.6 to 135 s of this film.** What stands on the table and what stands on
the board moved apart then, so no trial may cross it; the gyroscope's calibration had 0.4 deg/s of bias from it.

## Judging a real recording

The reference is the board's pose, itself good to a few tenths of a millimetre.
Worth going on with when, on every take but `close`, 95 % of the frames are
within 1.2 mm (the scan gate's limit, `gate.max_sigma_mm`) half a minute after
the board was last used, and `leave` comes back within the same.

Next, in this order: the scale held by the laser's stripe where the map leaves
what the board saw; learned features (XFeat, ALIKED with LightGlue) for finding
the way back once lost, and against this tracker on the same takes.
