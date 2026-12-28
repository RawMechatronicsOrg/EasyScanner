# The pose without the board

Research, not part of the app: how well the camera's pose can be had from the
scene's own texture once the board has given the scale. Python on a PC, on
recorded streams; what proves good is to be ported to `android/core/algo`.

The object and everything about it stand still; the phone moves.

## What is here

| File | |
|---|---|
| `tracker.py`, `patches.py` | The tracker |
| `inertia.py` | The accelerometer: its place in the phone, and the filter that carries the camera between pictures |
| `adjust.py` | The bundle adjustment of the last kept pictures and their points |
| `gyro.py` | The gyroscope's axes, delay and bias from the board's poses; the turn between two times |
| `cache.py`, `reference.py`, `judge.py` | A strobed film decoded once; the best poses its board can give; the tracker against them with the board hidden |
| `record.py`, `evaluate.py` | Takes for a phone without flashes: guides a person through five of them; runs the tracker on one with the board painted out |
| `lens.py` | The camera's calibration from the recordings' own views of the board |
| `board.py`, `geom.py`, `sequence.py` | The board's pose, the rolling shutter, reading a capture |
| `synth.py` | Recordings with a known trajectory (GPU) |
| `test_boardless.py` | The parts and the tracker on exactly known data |

```
python research/boardless/cache.py <capture> <cache>                     # about 60 MB a second of film
python research/boardless/reference.py <capture> --out <film>.npz --corners <film>.pkl
python research/boardless/judge.py <cache> <film>.npz --phone <other cache> <other film>.npz --corners <film>.pkl --hide print
```

numpy, scipy and opencv-python (4.11 or later); `synth.py` needs torch, and a GPU to be quick.

## How the tracker works

1. **While the board gives poses** (8 s here) pieces of the picture are found again
   in later frames and their places in space computed: a map in the board's
   frame, so in its millimetres.
2. **After that the board gives nothing.** The next pose is expected from the
   gyroscope (the turn) and the accelerometer (the shift), carried by a small
   Kalman filter that also says how well it knows. The video runs a little behind
   the sensors, so they always tell of the frame's own moment.
3. **Each mapped point is looked for only where that puts it**, within three sigma
   of what is not known (3 to 14 px), by its own piece of a kept picture warped to
   the new view. No frame is searched whole, and no point is matched against others.
4. The pose is fitted to what was found, with what was expected as a prior. A
   corner counts both ways, an edge only across, and each point by how well it has
   been found so far: a shadow's edge or a round outline moves with the camera.
5. A picture is kept when the camera has turned 2 deg or moved 12 mm. The last 12
   kept and the points they saw are adjusted together, each two neighbours' turn
   held by the gyroscope. The pictures the board gave the pose of do not move, so
   coming back to what they saw takes the drift off.
6. **Lost**, the sensors carry it on. A coarse search asks 80 pieces which shift of
   the camera they agree on, near first, then about the places of the kept
   pictures. A place found so is taken only when no other about it, a square or
   two of a chequered print aside, is nearly as good.
7. A pose that the sensors contradict by four sigma is not taken. One that few of
   the points looked for agree with, or that by its own reckoning may be 2 mm off,
   is followed but not told, and nothing is mapped from it.

When the accelerometer stops, hangs or loses samples the last speed takes its place.

## Measured on two strobed films (2026-12-28)

@@RESULTS@@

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
