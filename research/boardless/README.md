# The pose without the board

Research, not part of the app: how well the camera's pose can be had from the
scene's own texture once the board has given the scale. It was found in Python, on
recorded streams, and runs in a live scan on a PC in Rust (`android/core/track`,
`easyscanner-host --boardless`); what proves good there is to be ported to the phone.

The object and everything about it stand still; the phone moves.

## What is here

| File | |
|---|---|
| `tracker.py`, `patches.py` | The tracker |
| `inertia.py` | The accelerometer: its place in the phone, and the filter that carries the camera between pictures |
| `adjust.py` | The bundle adjustment of the last kept pictures and their points |
| `gyro.py` | The gyroscope's axes, delay and bias from the board's poses; the turn between two times |
| `cache.py`, `reference.py`, `judge.py` | A strobed film decoded once; the best poses its board can give; the tracker against them with the board hidden |
| `native.py` | The Rust tracker driven as the Python one: `judge.py --tracker native` |
| `stretch.py`, `parts.py` | A stretch of film decoded once; the way lost on purpose on a strobed film: the parts begun anew after it, and how they were laid |
| `phone.py` | What a live scan must be told once of the phone and its lens, from the film the camera is calibrated on |
| `record.py`, `evaluate.py` | Takes for a phone without flashes: guides a person through five of them; runs the tracker on one with the board painted out |
| `lens.py` | The camera's calibration from the recordings' own views of the board |
| `board.py`, `geom.py`, `sequence.py` | The board's pose, the rolling shutter, a capture as the tracker takes it |
| [`../shared/`](../shared/__init__.py) | What the other programs here have too: the lens, the board's corners and the solve of all poses with the print's real shape, a capture's files. `python research/shared/test_shared.py` |
| `walk.py`, `walk_check.py`, `walk_alone.py` | The way through a room of a walk that began at the board, and that way against the splat's cameras and the board; the way of a walk with no board against a reference: its losses, parts, size and drift |
| `synth.py` | Recordings with a known trajectory (GPU) |
| `test_boardless.py` | The parts and the tracker on exactly known data |
| `test_walk_alone.py` | The judge of a walk with no board, on a way whose errors are known |

```
python research/boardless/cache.py <capture> <cache>                     # about 60 MB a second of film
python research/boardless/reference.py <capture> --out <film>.npz --corners <film>.pkl
python research/boardless/judge.py <cache> <film>.npz --phone <other cache> <other film>.npz --corners <film>.pkl --hide print
```

`cargo build --release -p easyscanner-track` in `android/core` first, for `--tracker native`.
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
   With `best` in the options only the best so many of them are.
4. The pose is fitted to what was found, with what was expected as a prior. A
   corner counts both ways, an edge only across, and each point by how well it has
   been found so far: a shadow's edge or a round outline moves with the camera.
5. A picture is kept when the camera has turned 2 deg or moved 12 mm. The last 12
   kept and the points they saw are adjusted together, each two neighbours' turn
   held by the gyroscope. The pictures the board gave the pose of do not move, so
   coming back to what they saw takes the drift off.
6. **Lost**, the sensors carry it on. A coarse search asks 80 pieces which shift of
   the camera they agree on, near first, then about the places of the kept
   pictures. A place found far from the expected one, or after more than three
   lost frames, is taken only when no other about it, a square or two of a
   chequered print aside, is nearly as good. One turned by more than 0.16 to 0.3 deg
   from what the gyroscope says (the Rust tracker only) is compared with the best that has the
   gyroscope's turn: pieces that look alike a few millimetres aside agree with a turned pose, a hundred of them too.
7. A pose that the sensors contradict by four sigma is not taken, until they have
   carried it alone for 20 frames. One that few of the points looked for agree with,
   or that by its own reckoning may be 2 mm off, is followed but not told, and
   nothing is mapped from it.

8. **Lost for a third of a second** (`anew` in the options, the Rust tracker only, off by default, on in a live scan
   whose laser plane is known), the way goes on in a **part** with an empty map of its own. Its place is where the
   sensors put the camera, its size comes from the laser: a mapped point within 10 px of the laser's
   line is as deep as the line is there. It tells poses once it has 80 known points and 30 depths, one to three
   seconds later, and says that they are the part's own.
9. **The part is laid on the map before it** once both know the same place. Where to look is told by what the points
   look like (`meet.rs`), by a search in the picture, by the sensors where the way came straight back, or by the board. Then
   it is asked in the picture itself: the old map's points are looked for where that would put them. Three such
   findings from two places at least must agree within 4 mm. Then the two maps are one, and the poses told
   in the part are moved with it.
10. **With no board at all** (`alone`, the Rust tracker only; for a walk through a room, [`../../scantool`](../../scantool/README.md#without-a-board)) the first
   map begins with the first picture that shows the laser's line: up by the accelerometer, zero where the camera is. The laser gives
   every map its size as long as it lasts, and is asked whether the map has it: each point that the line passed is placed anew by the camera's
   shift alone, and its depth divided by the line's. No map tells poses before that is right to 3 % in three kept pictures in a row by twenty points at
   least; before that a map is put right by it. (The mapped points themselves are as deep as they were lit in every map, right or not: they
   passed one that was 45 % too large.) After a third of a second without a pose, where few points agree and those badly for a second, or where
   the map is over 6 % off by that word and nothing says otherwise for thirty kept pictures, the next part begins; after fifteen no pose is told. These parts are not
   laid by the tracker: `meet.rs` draws a table seen from above, and a room has walls. `scantool/places.py` does that.

When a sensor stops, hangs or loses samples the last speed takes the accelerometer's
place, and the last turn the gyroscope's, until both tell again. Through a rolling
shutter of 30 ms that costs, while a hand shakes, up to 3 mm without the one and 6.3 without the other.

## In a live scan

`easyscanner-host live --boardless` ([android/README.md](../../android/README.md#scanning-on-without-the-board)),
which [`../lines/strobed.py`](../lines/README.md) runs. Nothing of the scan's own
film is known beforehand there: the lens and the sensors come from the film the
camera was calibrated on, 2 and 5 minutes before these scans, the focus locked; the
print's shape from 25 views of it as they come; the map from ten seconds of the
board's poses. From then on the board is asked only where the way was lost, or where
it is seen whole and near and says half a second long that the map is over 1 mm off.

The two films of 2026-12-27 through the host. The error is against the board's own
poses, adjusted over each stretch it lay still:

| Frames by the map alone | run3, 83 s | run4, 212 s, the board turned by hand at 135 s |
|---|---|---|
| Error, median / 95 % / worst, mm | 0.16 / 0.30 / 0.53 | 0.23 / 0.86 / 1.8 |
| Within 1.2 mm | 100 % | 99.8 % |
| The same against poses with the other scan's lens | 0.31 / 0.47 / 0.78, 100 % | 0.62 / 1.1 / 3.9, 98.0 % |
| … with the lens of the film itself | | 0.57 / 1.3 / 2.5, 94.0 % |
| Without a pose | none | 168 of 7003 frames, while the board was being turned and until it was found again |
| The tracker's time at the camera's pace, median / 99 % / worst, ms | 3.5 / 14 / 35 | 4.1 / 17 / 38 |

**The first two rows are kind:** the reference there has the tracker's own lens, so an
error of the lens is in both and cancels. The three lenses differ by 0.15 % in the
focal length; the rows below them say what that is worth.

**The print helps here though nobody asks it for a pose:** it lies there all the time,
and is texture like any other. With noise in its place in the tracker's picture and
nothing for the engine to see, from 12 s into the scan on, so that only the case and
the table about the board were left:

| As if the board had been carried off | run3 | run4, up to where the board was turned |
|---|---|---|
| Error, median / 95 % / worst, mm | 0.50 / 0.99 / 1.67 | 0.46 / 1.43 / 3.22 |
| Within 1.2 mm | 98.0 % | 93.7 % |
| Without a pose | 11 of 2781 frames | one frame; from the turn on, all |

These are the ones to expect of a board really taken away; no such take was made yet.
They hang on what the ten seconds with the board showed. In the second half of run4, after
the turn and ten seconds with the board anew, the print hidden for 40 and then 48 s, it was
worse: 1.24 / 2.62 / 3.49 mm, 48 % of 2290 frames within 1.2 mm, 57 more without a pose.

With the board hidden and shown again where it was, in six runs through the two films, it
was taken for moved at run4's turn and at no other time; 33 times the way had just been lost.

The pictures come from a file here, at the camera's pace, and a frame is let go when
the next is there before its turn: 3 and 5 % were, more than half of them where the replay
opens the next file of the film, which a live run does not. With other work
on half of the computer's 16 threads 10 % were, and the error was the same. The time is one frame's in the host,
on four threads (Ryzen 7 9700X, in WSL), the engine's 4 to 6 ms not in it; a frame
comes every 33. While it is lost a frame takes 15 to 30, up to 100 with the PC busy.
The Python tracker takes 35 to 100. Judged by `judge.py` over the 23 starts below the
two do the same: the print hidden, 77.8 and 92.6 % within 1.2 mm in Rust, 76.3 and
92.5 in Python.

What decided it, the print hidden, the same 23 starts, % within 1.2 mm:

| The lens by | The sensors by | The board's poses by | run4 | run3 |
|---|---|---|---|---|
| the other scan | the other scan | its shape from the trial's 8 s | 77.5 (77.8 now) | 92.6 |
| the calibration's whole film | that film | its shape from the trial's 8 s | 81.0 | 90.2 |
| the calibration's whole film | that film | its shape from that film | 63.2 | 87.2 |
| the other scan | the other scan | the print taken for flat | 60.9 | 86.6 |
| 46 views, as `strobed.py` did before | the other scan | the print taken for flat | 47.7 | 39.4 |

A print turned by hand on the table lies otherwise, so its shape is found again then.
The board seen in part, or from far, gives a pose 0.4 to 3 mm off: going on with it
once there was a map left run4 1.3 mm off at its end.

The scan's cloud of the pencil case (run4), laid on the case's model by ICP: the
points' distance from it at the median, and how many points. The model was made from
the same film, so this says that nothing is bent, not that the size is right:

| | mm | Points |
|---|---|---|
| The engine's own, the board in sight | 0.52 | 107 000 |
| The same frames fitted (`--adjust`) | 0.20 | 201 000 |
| `--boardless`, the board in sight | 0.17 | 429 000 |
| `--boardless`, the engine without the board from 12 s on, up to where it was turned | 0.18 | 197 000 |

Without a flash the picture is read row after row while the hand moves. The board's
pose and the speed are then found together from each picture alone; on the synthetic
camera, at a hand's pace and 30 ms from the first row to the last, that holds to 0.6 mm
at the median. **No real film without a flash was tried.**

## Measured on two strobed films (2026-12-28)

Two scans of a pencil case on a bent board, a flash in every frame, the laser in
every second one; `judge.py` hides the board. The tracker knows what a scanner
would: the lens and how the sensors sit from the other film, the board from 8 s of
this one. Error: the worst of 27 points over the board, against poses adjusted
over the whole film with the board's real shape. The tracker was tuned on run4;
run3 was kept back, but the lens was first taken from run3's own seconds, which
failed (54 % and 29 %), and from the other film since.

One long stretch of each, frames within 1.2 mm (median error, mm):

| Hidden | run3, 85 s without the board | run4, 103 s |
|---|---|---|
| nothing: the print is texture like any other | 100 % (0.24) | 99.7 % (0.43) |
| 80 % of the print's squares | 99.8 % (0.42) | 96.6 % (0.53) |
| the whole print | 98.4 % (0.54) | 89.7 % (0.63) |

Not one frame was lost in run3, 0.1 to 0.6 % in run4, all but a few where the board is
being turned by hand and the trial ends. The laser's points of the case, by these
poses of run4, lie 0.37 mm from its model at the median with nothing hidden and
0.42 with the print hidden; by the reference's poses 0.36.

**These stretches start well.** 23 starts, 8 s of the board and 12 s without, each
by its own 8 s:

| | run4, 14 starts: within 1.2 mm / lost | run3, 9 starts |
|---|---|---|
| nothing hidden | 95.1 / 0.1 | 100 / 0 |
| the print hidden | 76.3 / 3.2 | 92.5 / 0 |
| the print hidden, before the checks | 73.7 / 0 | 91.6 / 0 |
| the print hidden, no accelerometer | 75.8 / 0.3 | 84.6 / 0 |

With the print hidden seven of the 23 starts are under 75 % (22 % the worst): 8 s from one
side teach the board and the scene badly. From 190 s of run4 the camera goes where
nothing is mapped and is lost for half of the time; before the checks it was not
lost there but up to 40 mm wrong, and did not say so.

One start, 155, was 18, 38 and 68 % in three versions that hardly differ: its error
is about the limit all along. So a few per cent on run4 are no difference, and the
accelerometer is worth something on run3 only.

The reference itself is good to about 0.2 mm on run3 and 0.3 on run4: smaller
differences mean nothing.

### Broken on purpose

Pictures of noise for some seconds, sensors that stop: `none` 19 starts, `print` 6;
what the 6 s after the fault are like, before the checks and now.

| Fault | Hidden | Over 3 mm wrong, % | Worst, mm |
|---|---|---|---|
| 5 s of noise | none | 5.6, now 0 | 90, now 1.6 |
| 8 s of noise | none | 5.4, now 0 | 64, now 2.0 |
| the accelerometer hangs | print | 18.6, now 0.2 | 70, now 3.1 |
| the accelerometer stops | print | 1.2 and 75 lost, now 0.2 and 0 | 15, now 3.1 |
| its bias jumps by 300 mm/s2 | print | 12.0 and 4 lost, now 0 and 14 | 111, now 2.7 |
| a picture repeated for 1 s | print | 6.5 and 32 lost, now 1.6 and 57 | 12, now 4.4 |

After 3 s without pictures it is back within 0.1 s in five of the six starts, after 5 or 8 s
within 0.3 s at the median and 4.4 at the worst, but for one start with the print hidden
and one with nothing hidden, which were not back in 6 s. After a repeated picture three
of the six were not. Nothing is ever told from pictures of noise.

A long dark, as when the phone is laid aside: after 30 s on run3 and twice 40 s on run4 it went on
by the map, 100 and 96.9 % of the frames then within 1.2 mm. What the accelerometer sums up over
that time is metres a second; taken for the phone's speed it kept the way lost for good.

### What is still wrong

- **It does not know how wrong it is.** `sure_mm` is a third of the error at the
  median, on run4 with nothing hidden a fifth: what the map's points share is not in it.
- **The turn is not searched.** Turned 2 deg wrong while lost, three of six starts
  did not come back within 6 s; at 4 deg, five.
- **Not one live scan was made with it yet**: the two films went through the host
  again, at the camera's pace too, and a synthetic phone through all of it. The map
  only grows, about 2000 points in the two minutes between run4's two beginnings.
- **A board shoved or turned out of sight** goes unnoticed until it is seen again over
  4 mm from its place; the frames since it was last seen there are then left out of the
  scan, the good ones among them too. By less than 4 mm it is taken for the map's own
  drift, which came to 3.0 mm at most over half a second, the print hidden for two minutes.
  Shoved without a turn, and the way lost before it is seen again, it is not noticed at all.
  Only the synthetic camera had such a move; on run4 the hand was seen.
- **A knock on the phone in the last twentieth of a second the board is seen**, without a
  flash, can cost seconds without a pose: the sensors' speed is kept, and it is the wrong one.
- **The board was hidden, not taken away**, and the camera stayed near the table. A
  take where the board really leaves is owed, and one that walks off.
- **The lens decides.** Found from 14 s of the same film it gives 1.2 to 1.6 mm of error; from
  another whole film of the phone 0.2 to 0.6.

### Lost, and on in a part of its own (2026-12-29)

`parts.py` on the two films, the print hidden, 6 s of the board and then none. *Gap*: no picture for half a minute or
more, then the table from another side. *Overlap*: the picture's negative for 6 s, so that nothing the map knows is
there, then half of the table as it was and half negative. Frames with a pose since the loss, %, without parts and with
them; and how far off the frames of the part were once it was laid, mm at the median:

| | Without | With | The part |
|---|---|---|---|
| Gap, run4 18 to 100 s | 0 | 88.8 | 0.80 |
| Gap, run4 18 to 64 s | 56.2 | 89.2 | 0.63 |
| Gap, run3 48 to 84 s | 94.5 | 97.4 | none needed |
| Gap, run4 64 to 100 s | 93.1 | 94.3 | none needed |
| Overlap, run3 84 s | 57.4 | 90.8 | 0.97 |
| Overlap, run3 48 s | 56.8 | 76.1 | 0.47 |
| Overlap, run4 18 s | 46.2 | 60.8 | 1.09 |
| Overlap, run4 64 s | 47.0 | 43.2 | never laid |
| Overlap, run4 100 s | 0 | 0 | two, never laid |

No part was laid wrongly in these. A part is up to 2 % too large or small over its first seconds. The laser's
depths alone are steadier than that: 0.1 to 0.3 % from one two seconds to the next, and up to 0.3 % off by its calibration, which the
board's map tells beforehand. Without the option nothing is changed: the same poses to the last bit.

Through the host, run4 with its 29th to 95th second cut out, the print in sight as texture: a part was begun 0.9 s after
the gap and laid 1.4 s later, and its frames are in the fitted cloud. A frame took 4.7 ms at the median, 23 at 99 %, 39 at most.

What is not proven or not good yet:

- Every one of these parts began after a map with the board. Those of a walk with no board at all are judged by `walk_alone.py`, below.
- A part nobody could lay is left out of the scan. The first seconds of one, before it has its size, are too.
- A part laid is moved as a whole. What it bent within itself stays, but for the pictures adjusted together a little later.
- Once laid nothing asks again whether that was right; only the board would show it.
- **After eight seconds of dark the way is not found again within four seconds in 21 starts of 48**, after three in 8 of 52.

Until 2026-12-29 one start in 52 with three seconds of dark (run4, 64 s) went on 3 to 8 mm off for good. The first pose after the
dark was turned by 0.9 deg to suit 130 wrong pieces, while the gyroscope was 0.09 deg off, and the map was built on from there. Refusing
such poses is no cure: the gyroscope is itself up to 0.9 deg off after three seconds now and then, and 3 starts of 22 got worse. Now
both are looked for, and the one that more points agree with is taken:

| Starts all along the two films | Frames with a pose in the 4 s after, % | Over 3 mm off, % |
|---|---|---|
| 3 s of dark, 52 starts: before, now | 78.8, 79.3 | 2.2, 0.2 |
| 8 s of dark, 48 starts: before, now | 54.4, 52.9 | 0, 0 |

### A walk through a room (2026-12-28)

The walk of 2026-12-27 a splat was made of (`../splat`): the board on the desk for the first
seconds, then four minutes and 28 m through a workshop, a flash in every frame. `walk.py`
gives the tracker the board's poses while it is in sight and nothing after; the lens and the
sensors are those of the calibration film before it. `walk_check.py` holds the way against the
splat's 791 cameras and against the board where it is in the picture again, which the tracker
is not told.

| | |
|---|---|
| Frames with a pose, 246 s without the board | 99.2 % of 7236 |
| From the splat's cameras, laid on them by all | 31 / 65 / 264 mm at 50 / 90 / 100 % |
| Its size against theirs | 1.3 % |
| Off the board after 110 s, and after 121 s | 38 mm and 2.6 deg, 79 mm and 1.8 deg |
| Time a frame, on eight threads, from the file and not at the camera's pace | 8 ms, 22 at 99 % |

**One setting of four did that.** With the scene taken for 5 times as far as a table instead of
4 the same turn at 120 s bent the way by half a metre, and at 4 with a shorter bridge, or at 6, it
was lost there for good. What goes wrong is always the same: a quick turn to where nothing is known.

What the table's tracker needed for a room (`far`, `bridge` in the options, off by default):
its limits in millimetres, and the floor. It threw away every point 40 cm below the board. And
where no known point is left, the map is carried on for up to three seconds by where
the sensors put the camera; without that it was lost at the first turn from the desk to the wall.

The largest differences are the splat's: at 45 to 51 s and at 108 s of the walk its cameras turn by up to
8.9 deg from one frame to the next where the gyroscope felt nothing of it. From frame to frame
the two are 0.05 deg (this) and 0.09 (the splat) off the gyroscope at the median; that is no fair
match, for this tracker is led by the same gyroscope.

What is left is drift: nothing holds the map's turn over minutes, though the gyroscope and
gravity could, and nothing is adjusted once it is out of the last twelve kept pictures.

### What does not make it faster in a room (2026-12-29)

On the first live walk, 240 s and 21 m, the tracker's time grew from 5 to 26 ms a frame and the host left out 487 frames of 8763, most of them
in the last minute. Tried on that walk and on the one above, the board given until the first step away and then never told:

| | Points in the map | Off the board after 27, 13, 15, 32 and 55 s without it, mm |
|---|---|---|
| as it is | 30 000 | 2.7, 2.3, 1.2, 1.0, 1.2 |
| at most 500 points looked for (`most`) | 84 000 | 2.4, 1.5, 0.8, 0.6, 0.8 |
| at most 300 | 121 000 | 4.3, 3.0, 1.2, 1.0, 1.4 |
| a picture kept every 32 mm and 2 deg, not 16 and 1 | 29 000 | 1.5, 1.3, 0.3, 0.3, 0.4 |
| every 48 mm and 3 deg | 28 000 | 2.5, 2.6, 0.4, 0.5, 0.7 |

Fewer points looked for made it slower, by a third and more: those left out are found again as new ones, and the map swells. Fewer pictures kept saved
about a tenth of the time; the other walk came back to the board worse with it, 255 mm off instead of 183. So nothing was changed. What does make it
faster is [the best points only](#points-made-by-the-laser-and-only-the-best-points-2026-12-30).

The same work takes very different time on the same PC. The film of that walk, played through the host and the scan tool at its own pace, had
2.5 % of the frames of the last 100 s over the 33 ms there are for one; played again, the room's builder at a lower priority to help, 28 %; the
live walk had 13 %. What else the PC did then was not recorded, and that is what to look at next.

### How fast the camera may go under a flash (2026-12-29)

The live gate refused points while the camera went faster than 80 mm/s or 15 deg/s, for a rolling shutter's sake, and for five frames
after: 28 to 49 % of the frames of the seven scans of that day. A flash of 0.3 ms takes the whole picture in one moment.
So their points were held, by the live poses, against the surface the whole film gave afterwards (`../postscan`), on four of the scans:

| Frames | Point to that surface, median, mm |
|---|---|
| taken | 0.50, 0.35, 0.20, 0.22 |
| refused: too fast | 0.43, 0.30, 0.14, 0.26 |
| refused: turning too fast | 0.47, 0.39, 0.21, 0.14 |
| refused: just after | 0.46, 0.32, 0.20, 0.24 |

Under a flash it allows 200 mm/s and 40 deg/s now. In two of the four there were some 40 frames beyond 200 mm/s, no worse either; that is too
few to go by.

### Points made by the laser, and only the best points (2026-12-30)

The laser's line goes with the camera. Where it crosses an edge is a corner that slides along the edge, and on a film such
points are seen to run. How many there are, by the films as they were tracked: a point is one of them when, seen near the
line, it moves with the line and not with the points about it.

| | run3 | two scans of 2026-12-29 | the live walk | the walk of 2026-12-27, to where it is lost |
|---|---|---|---|---|
| Points that go with the line, of all ever found | 0 of 666 | 0 of 4193, 0 of 2498 | 55 of 38 871 | 2 of 14 470 |
| … of the points that agree with a pose | 0 | 0 | 1 in 100 000 | 0 |
| Points that agree and are within 12 px of the line, % | 0.03 | 0.05, 0.02 | 0.54 | 0.10 |
| The camera moves without these, 95 % / worst, mm | 0.001 / 0.01 | 0.003 / 0.03, 0.001 / 0.01 | 0.07 / 0.74 | 0.04 / 2.2 |

So they are there, in a room, and do no harm: three of the 55 agreed with a pose at all, 28 times of 3.3 million, and two of these were no
nearer to the line than 16 px when they were born. 47 were born on the line itself, on dark things and far off, where it is mostly 7 to 20
greener than red: the mask asked for more than 20, and for 14 more than what is about it. The burnt-out middle of a bright line was
no leak. The mask errs the other way too: a monitor's icons and blue bars are taken for the line, and up to 80 known points in a
picture hidden with them.

A mask that also takes what is thin and long, however faint, and leaves what is bluer than a green laser, was tried. On that walk up to its
175th second it left 37 of 85 points that were born on the line and found on it ever after; a monitor's green icons it hid as well. The poses were no better
for it, for there was nothing to mend, and it took 0.7 ms more of one thread a picture. So it is not kept.

**Only the best points.** Every known point that should be in the picture is looked for in it: in a room some 800 at the median and up to
3000, and half of them are not found, for they are behind something. `best` in the options (the Rust tracker only; the host's is 250 in a room and off at a table) looks only
for so many, those that tell the most of where they are: their place is well known and their piece steep, they were found of late, and are seen
from near to a look they have. After Zhao and Vela, Good Feature Matching, T-RO 2020.

What becomes of the others decides. With 250 of them, run4 from its 18th second with the print hidden, the hardest of the table films, and
the live walk; the times are of one thread, median / 95 %, ms:

| In a picture that is kept the others are | run4, frames with a pose | run4 | The live walk |
|---|---|---|---|
| as it was: all are looked for in every picture | 100 % | 32 / 53 | 28 / 79 |
| not looked for, and nothing new is taken where they should be | 86.5 % | 10 / 15 | |
| all looked for | 99.7 % | 11 / 48 | 14 / 76 |
| looked for in turns, 250 of them, nothing new where the rest should be | 88.7 % | | 12 / 49 |
| **in turns, nothing new where one of the rest should be that was found the last time** (`best`) | 99.3 % | | |

The last two rows for run4 and the last for the walk were taken with less else on the PC: 7.1 / 17 and 7.7 / 20 there against 21 / 37 as it was, and
10 / 43 against 23 / 65. With 150 instead of 250 the last row has 98.2 %.

Which ones are chosen matters on that film too: by the score 99.7 % of the frames have a pose, by the best of each part of the picture 94.4 %, by
every 3rd or 4th point 70.2 %. Taking point after point what takes the most off the pose's doubt, as Zhao and Vela do, was no better than the
points' own score on any of seven films.

**In a room it ends the slow frames.** The live walk of 2026-12-29 through the host, `replay --pace --room`, at the camera's pace, once each:

| | ms a frame, median / 95 / 99 % | Frames over 33 ms | Let go | Off the reference, median / 90 %, mm |
|---|---|---|---|---|
| `--best 0`, as it was | 9.8 / 31 / 47 | 260 of 7398 | 257 | 2.5 / 9.9 |
| 250, what `--room` has now | 5.9 / 21 / 27 | 11 of 7458 | 185 | 2.5 / 7.2 |

What is still let go falls in the first 0.6 s of the film's files, for the replay opens another one each five seconds, which a live run does not; elsewhere, once the
first minute was over, it was 28 frames and is none. The room was not built beside it, as it is in a live walk. (The other numbers of `best` here were taken with the mask
that was tried.)

All the slow ones are pictures that are kept, and half of their 43 ms is the adjustment of the last twelve of them, which grows with the points they
saw; a quarter is the known points. The error stays as it was with the tracker alone too: over three runs each,
with 3 % of the frames left out by lot, 2.2 mm off the reference at the median and 6.4 at 90 %, against 2.4 and 8.9; in one with none left out 3.5 and
13.6 against 2.1 and 8.0. The same walk with no board, from its first
picture: a pose in 87.3 % of the frames, 87.4 as it was, 1.8 mm off, 1.9 as it was; both lose most before its 71st second, where the board is
painted out of the picture, and have 100 and 98.4 % after it. The walk of
2026-12-27, the board not told after its first seconds, is lost for good either way: as it was after 74 s, and with `best` it went on for a minute more
on a map 15 to 75 cm off.

**At a table it is better left off.** There no time is short, and the map gets thinner: on a scan of 2026-12-29 the camera went on quickly to where the
map had 57 known points instead of 489, and the way was lost for half a second and more, in both of two runs. After three seconds of dark, 41 times
on five films, the way is found again about as well: a pose in 93.8 % of the frames of the next four seconds, 94.8 as it was.

### Which features find the way back

Measured by programs that ran on the tracker as it was on 28 December and are not
kept here (`relocate.py`, `learned.py`: `git show 4fc48c1`): a new picture
against one kept picture, the print hidden, the turn told to a degree. Pose
found / within 5 mm, %:

| | 0-10 deg apart | 10-20 | 20-30 | 30-45 |
|---|---|---|---|---|
| ORB | 37 / 23 | 16 / 7 | 4 / 0 | 0 |
| SIFT | 51 / 36 | 24 / 13 | 7 / 3 | 3 / 0 |
| Corners straightened by the gyroscope | 64 / 44 | 47 / 18 | 17 / 5 | 4 / 0 |
| ALIKED with LightGlue | 83 / 56 | 69 / 30 | 47 / 11 | 30 / 6 |

With many recent kept pictures the learned ones are no better than the
straightened corners; their use is a far view. XFeat, DISK and SuperPoint were not tried.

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
within 1.2 mm (the number of the scan gate's limit, `gate.max_sigma_mm`, though that is a sigma and this the worst of 27 points) half a minute after
the board was last used, and `leave` comes back within the same.

Next: a live scan with the board really taken away.
