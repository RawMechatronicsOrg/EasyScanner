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
| `adjust.py` | The bundle adjustment of its last kept pictures and their points |
| `gyro.py` | The gyroscope's axes, delay and bias from the board's poses; the turn between two times |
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
   gyroscope (the turn between the two frames' middles) and the last velocity
   (the shift). Each mapped point is looked for only within 14 px of where that
   puts it, by its own piece of the first picture it was seen in, warped to the
   new view.
3. The pose is fitted to what was found, each point through the row it was seen
   by (20 ms of rolling shutter), points that disagree weighing little.
4. A picture is kept when the camera has turned 2 deg or moved 12 mm. The last 12
   kept and the points they saw are then adjusted together, each two neighbours'
   turn held by the gyroscope. The pictures the board gave the pose of do not move,
   so coming back to what they saw takes the drift off.
5. A sighting counts by its piece (a corner is known both ways, an edge only
   across), and by how well its point has been found so far: a shadow's edge or a
   round outline moves with the camera.
6. The fit says how far off it may be. Past 2 mm the frame is lost: no pose is
   given and nothing is mapped from it, but the next frame is looked for from there.

No frame is searched whole, and no point is matched against all others. There
is no way back once the points are out of the 14 px.

## Measured on a strobed film (2026-12-28)

`judge.py` on run4, seven starts, 8 s of the board and then none; a share of the
frames within 1.2 mm / lost, %. Before: the map frozen when the board goes.

| Hidden, s without | Before | Now |
|---|---|---|
| nothing, 15 | 95.6 / 2.0 | 97.9 / 2.0 |
| 80 % of the print, 12 | 74.2 / 11.1 | 86.1 / 10.1 |
| the whole print, 12 | 45.2 / 38.6 | 73.8 / 17.2 |

The board of run4 was turned by hand from 130.2 to 135 s: the start at 110 is no
still scene after 20 s, and the 2 % lost with nothing hidden are that. Those
moments had also spoilt the gyroscope's calibration (0.46 deg/s of bias), which
is found robustly now: 0.03 deg over a quarter of a second, 0.3 over 12 s.

What is left with the print hidden: two jerks (up to 316 and 231 mm/s) after which
the points are not found again, and drift of 2 to 3 mm where the camera leaves what
it mapped. The fit's own reckoning tells a lost pose from a good one but is no
measure: with nothing hidden the error is 2.9 times what it says at the median. The
settings were chosen on this film; a second one has not been tried.

## Measured on synthetic recordings (2026-12-25, the tracker before the adjustment)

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

## Judging a real recording

The reference is the board's pose, itself good to a few tenths of a millimetre.
Worth going on with when, on every take but `close`, 95 % of the frames are
within 1.2 mm (the scan gate's limit, `gate.max_sigma_mm`) half a minute after
the board was last used, and `leave` comes back within the same.

Next, in this order: the scale held by the laser's stripe where the map leaves
what the board saw; learned features (XFeat, ALIKED with LightGlue) for finding
the way back once lost, and against this tracker on the same takes.
