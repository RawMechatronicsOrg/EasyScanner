# A room as a splat, from one walk with the flash

Two ways lead there:

- **[On top of a finished room](#on-top-of-a-finished-room)**: one command after a walk with the [Scan Tool](../../scantool/README.md). Free walls, floors and posters are clean, no COLMAP, nothing by
  hand; things of many thin parts come out ragged or fall to pieces, and the wall right beside them is no cleaner than before.
- **[From the walk alone](#from-the-walk-alone)**: the older way, seven steps and an hour. Sharper in clutter, dirty on free walls: [why](#why-the-older-splats-are-dirty).

Neither is part of a scan: nothing here runs unless it is called.

## On top of a finished room

```
python on_cloud.py ROOM                       on Windows: .\run_gsplat.bat on_cloud.py ROOM
```

`ROOM` is the folder of a room that was built with `--seen`: then the walk's pictures and their mended places lie beside it in `seen.npz`. The guide builds so when it is started with `--seen`, or with `--names`
(which wants models for the names of things as well). A recorded walk without it is built again from `scantool/` by

```
python build.py CAPTURE --way WAY --walk WALK.json --farm farm.json --out ROOM --seen
```

Nothing else is asked for. Into `ROOM/splat` (or `--out`) come `room-splat.ply` for any viewer (y down, the floor at 0, even light), `sheet.jpg` to look at first, `splat.json` with the numbers,
`splat.pt` and `light.pt` for other programs. It needs an NVIDIA card, torch and gsplat 1.5, as `train.py` does. A walk of four minutes took a quarter of an hour on an RTX 2060 SUPER that others
used at the same time, 4 minutes of it for the light; 2.4 GB of the card, some 3 GB of the PC's memory. It keeps to half of the card's memory; on a card of 6 GB say `--memory 0.8`.

How it goes:

1. `scene.py` reads the room and the pictures. `light.py` finds the lamp, its beam, the phone's curve and the light that the walls throw back, from what the same places look like from near and
   far, and takes all that out of the pictures; where the picture's own depth says that something stands before the lamp, the picture is not believed. No calibration film.
2. `start.py` lays flat gaussians on the room's cloud, many where there is something to see, few and large on plain walls. Cloud points that most pictures look through go; thin things that the
   room's cubes of 15 mm lost, a printer's posts or the arm of a lamp, come from the pictures' own depths where three of them agree.
3. `on_cloud.py` trains. **How hard a gaussian is held to the cloud goes by how little the pictures can tell there.** On a plain wall it hardly moves: no picture can say where a white wall is, and
   there the smears were born. In clutter it may go 25 cm. Where nobody looked there is mostly a hole; the older way fills most of it.

### What it is worth

20 s in every 80 of a walk were kept back: their pictures and laser lines had no say in the room, the light or the splat, only in the way, which was mended by the whole walk, for both ways alike. Each
drew those pictures, each picture's place fitted to each splat. One training each; the older way with other dice came out 0.35 dB better, so a difference under half a dB says nothing.

| | 27 December, older way | on the room | 29 December, older way | on the room |
|---|---|---|---|---|
| Dirt on free wall, from places beside the walk | 3.2 % | **0.56 %** | 1.9 % | **0.48 %** |
| the same from the kept-back pictures' own places | 2.8 % | **0.75 %** | 1.5 % | **0.48 %** |
| Surface with something hanging before it, or half there | 26 % | **2.3 %** | 10 % | **2.0 %** |
| Depth against the laser, median / 90 % | 19 / 198 mm | **13 / 54 mm** | 12 / 108 mm | **10 / 76 mm** |
| PSNR | **28.5 dB** | 25.7 dB | **30.3 dB** | 27.2 dB |
| LPIPS, less is better | **0.19** | 0.23 | **0.18** | 0.22 |
| Fine contrast of the film kept | **0.46** | 0.27 | **0.57** | 0.44 |
| Drawn where nobody ever looked | 75 % | **35 %** | 70 % | **40 %** |

"Free wall" is plain wall away from things: a third of a picture that shows walls, a thirtieth of one that shows clutter. Dirt is the RMS of the brightness in even light between 1 and 20 cm, each
splat brought to the same white wall first. It is read twice, in light and in the phone's numbers; the reading less kind to the new way stands here. By the same measure the filmed pictures
themselves, shadows and all, have 2.3 and 0.9 %. The method was tuned on the walk of 27 December; one detail of the light, the hue of dark things, was looked at on the 29th. The numbers of the 29th
are of the finished command, run once, and nothing was changed after it that touches them; those of the 27th are of the version it was cut down from, which gave the same on a made-up room.

**No better, or worse, than the older way**

- **Things of many thin parts.** Of two 3D printers one has ragged posts, the other falls apart: most of its frame is gone and black pieces are left on the wall. 4 to 6 dB behind there, fine
  contrast a quarter of the older way's. On the 29th a printer's frame
  is gone as well (by eye), and what is lost in dB is spread over most of the visits.
- **The wall beside things.** Read by a reviewer on 17 kept-back pictures of each walk, all smooth light surface that the measure above leaves out: 3.5 % against 3.3 % on the 27th, 4.1 % against 3.9 %
  on the 29th. No gain there.
- **Shadows of the moving lamps stay** in part: grey streaks behind the printers' top bars. The picture's own depth explains a third of the plainly dark places on white wall, the rest is only trusted
  less.
- Pale rims beside posts, and a soft light band along the corners of walls.
- Screens are smeared: their light does not come from the flash, and it is only marked, not told apart.
- Dark wood and leather come out a little olive. The cause was not found.
- Coloured walls would come out paler than they are: nothing tells the lamps' own tint from the paint. Not tried.

**Why the printers fall apart** is only partly known. Looked into afterwards, on the walk of the 27th:

- Nothing speaks for a thing that was moved or a visit that stands wrong. The table has the same height in both of its visits to 5 mm, its cameras lie 4 mm from those that were solved for the older
  splat, and the older way draws the printers whole from the same pictures. Features could not be matched between the two visits of the table, which see it from different sides.
- The pictures' own depths are wrong there. Held against features that several pictures of one visit triangulate, they have what the cloud lacks some 9 cm too far off (median), towards the wall
  behind. Whether the net draws it so, or the laser's points on that wall pull it there when the depth is put right (on black the laser is not seen), was not told apart. Either way the cloud has
  no surface where the frame is, and its colour ends on the wall.
- Putting these depths right by such features, tried in two trainings, brought 0.9 and 0.8 dB at one printer seen from above and nothing sure anywhere else (all the printers together 0.2 dB), and is
  not in the code. Bolts and letters can be triangulated, smooth black posts have nothing to hold on to, and where the mistake was over 5 cm it only fell from 9 to 6 cm. What would be next: depth
  from the posts' edges in neighbouring pictures.

### What did not help

Each tried once, on parts of the walk or with short trainings, with a difference too small to tell from chance: solving all poses together by matched features (0.56 to 0.50 px), Gauss-Newton against
Adam for them, 2 cm of freedom in clutter against 25, points that only two pictures agree on, round and half-transparent gaussians in clutter, masks open there, a gain that differs over each
picture. Some of it is still in the code because the measured version had it.

### A walk that would do better

1. Screens and lamps off: they glow through the whole exposure and are smeared.
2. Leave everything where it stands until the walk is over: chair, bag, printer's head.
3. Thin and cluttered things from 50 to 70 cm, slowly, from three sides, within one stretch of the walk.
4. Walls from about a metre, once straight on; nearer than 40 cm they burn out.
5. Come back to every corner once: what one picture has wrong the other visit puts right.

## Why the older splats are dirty

Short trainings of `train.py` on the poses of two finished splats, one thing changed in each, and the finished splats themselves read by the same measure (31 December 2026). Dirt: the RMS of the
brightness in even light between 1 and 20 cm on plain wall, from places between the walk's cameras.

| Mended alone | Squared dirt gone, 27 December | 29 December |
|---|---|---|
| The light goes by the room's distance, not by the splat's own depth | 38 % | 29 % |
| Start from the room's cloud, not from `seed.py`: a third of its points for blank walls hang over 3 cm before them | 24 % | 14 % |
| and no pull to each frame's own laser line besides | 20 % more | 5 % more |
| Shadows of the lamps and glow masked, the two not told apart | 24 % | not asked |
| A light that differs smoothly from frame to frame | 10 % | not asked |
| The film's range, 16 to 235 and not 0 to 255 | 6 % | not asked |
| Rates of learning that come to rest | nothing | not asked |
| **All together** | **88 %** | **72 %** |

One run each; the same run twice gave 2.84 and 2.80 %. The causes overlap, so the lines do not add up. What is left is not explained. On the 29th the start from the room and the dropped pull lowered
the dirt, but not the number of places that are off by more than 5 %: it rose by a tenth to a quarter.

- **The worst dark smears are no shadows**: the six dirtiest patches were looked at in the film, 70 to 97 frames each, and none has a shadow there. A point that hangs before a blank wall is told to
  be nearer to the lamp, so to be lit more strongly, so it learns to be dark. No picture can object: a white wall looks the same with the point on it or before it.
- **Shadows are a part of it all the same**: the 7 % of the wall over which they often pass hold 37 % of the dirt.
- **Rows of dark dashes** are cracks: each frame's laser line pulls a strip of wall to its own range and ploughs ridges, and from aside one sees between them.
- **Cleared**, for plain walls only: poses, the number of points and of steps, too few views.
- **Not asked**: spherical harmonics, burnt-out and dark frames, the pull that wants no holes, things that moved, the phone's curve.

"All together" in the old trainer is a proof and no recipe: it costs 3.5 to 5 dB, for thin black things dissolve. That is why the new way starts from the room.

## From the walk alone

The phone is carried through a dark room, every frame lit by a flash of 2 ms and
crossed by the laser's line. The pictures give the camera's path and the
colours; the line, a range finder calibrated from 0.7 to 1.6 m, gives the metres
and the depth of the blank walls, where the pictures have nothing to hold on to.
Out comes a gaussian splat, upright and in metres.

The walk itself is [`../lines/room.py`](../lines/room.py): it calibrates the
camera and the laser's plane on the board, then films. It leaves a capture with
`walk.json`. Then:

| Step | | Time |
|---|---|---|
| `python frames.py CAPTURE WORK` | Frames to use, the line in each, its ranges, masks | 1.5 min |
| `python poses.py WORK --colmap "..."` | Where each was taken from: COLMAP 4 | 20 min |
| `python screens.py WORK --sheet f00274 ...` | Only if a screen was on in the room: read its corners off, write `screens.json` | by hand |
| `python bundle.py WORK` | Metres: the scale by the laser, and all poses solved again with its ranges and the turns by the phone's gyroscope | 2 min |
| `python seed.py WORK` | Points for the blank walls; the room set upright | 2 min |
| `.\run_gsplat.bat train.py WORK` | The splat | 23 min |
| `.\run_gsplat.bat render.py WORK --film --ply` | A film along the walk, `room.ply` for viewers | 2 min |

COLMAP is the slow one, and it lives on the processor: with other work on it the
same walk took 107 minutes.

Where the walk began at the board, the tracker of [`../boardless`](../boardless/README.md)
gives the poses to start from, and a better lens goes with them:

| Step | | Time |
|---|---|---|
| `python relens.py WORK --calibration FOLDER --board-until S` | After `frames.py`: the lens of `phone.py`, the laser's plane by it | 1.5 min |
| `python from_walk.py WORK --db DATABASE --way WAY.npz` | In place of COLMAP's mapper: the tracker's way, its loops closed by COLMAP's matches | 5 min |

`WAY` is what `../boardless/walk.py` leaves. COLMAP still finds and matches the features;
`from_walk.py --scene` starts from any other solution.

`WORK` is a new folder outside the repository; it takes about 1 GB, 6 while it
trains. The times are for a walk of 4 minutes on a Ryzen with 16 threads and an
RTX 5060 Ti with nothing else on them.

`bundle.py` and the last two need torch with CUDA (`bundle.py --device cpu` does
without, slowly), the last two gsplat 1.5. On Windows gsplat builds its kernels
when first used, for some minutes, with Visual Studio 2022 and the CUDA toolkit
torch was built for: `run_gsplat.bat` sets them up, `GSPLAT_PYTHON` names the
Python. Set `TORCH_CUDA_ARCH_LIST` as your other gsplat projects have it, or each
builds the kernels anew after the other. On Linux call `python train.py`.

COLMAP in a container:

```
python poses.py WORK --colmap "docker run --rm --gpus device=0 -v {work}:/w -w /w IMAGE colmap"
```

### Before the walk

- **Switch off screens and lamps.** They glow through all the 33 ms of the
  exposure, the flash lasts 2: near them a moving frame shows everything twice,
  and a screen's picture changes. `screens.json` only limits the damage.
- Go slowly, sideways along the walls, each place from two or three sides.
- At a blank wall keep something with a pattern in the picture. The path breaks
  there; `poses.py` takes more frames from the film round the gap and joins the
  pieces.

### What the older way is worth

One walk, a workshop of about 4 x 3 m, 4 minutes, 27.12.2026: 791 frames of 831
placed, 27.8 m of path. By 50 frames kept back from the training:

| | |
|---|---|
| PSNR, mean / worst | 32.6 / 21.6 dB |
| Depth against the laser, median / 90 % | 9.8 / 18.6 mm |
| Scale against a printed board on a desk, squares of 45 mm | 0.5 % too large |

The scale owes nothing to the board, which was seen in ten frames; nothing in the
room has been measured with a tape yet. The worst frames are those with the
monitors. Things seen from one side only, and what was filmed from nearer than
half a metre, are blurred. The walls are blotched: the lamps moved with the
phone, and the light is modelled as a beam, a gain for each frame and a fall with
the distance, without shadows. [Why they are blotched](#why-the-older-splats-are-dirty).

### Where the pictures mislead

Joined is not right. Solved twice from the start, this walk came out the same to
1.7 mm (median), but for some thirty frames at a blank wall that differed by 10 cm
and 5 degrees, and the gyroscope had both wrong: by 12 degrees and by 8. A few false
matches hold such frames together, and neither the pictures' errors nor the count of
frames shows it. `bundle.py` therefore ties each frame to the next and to the
eighth after it by the gyroscope's turn; it prints how many pairs disagree by more
than a degree before and after. With that the two solutions agree to 3.4 mm in nine
frames of ten (8.5 without) and to 51 mm in the worst (225). In a short training on
the same frames the pictures came out as before (30.74 dB, 30.75 without) and the
depth better: 31 mm off the laser at 90 % instead of 39. It is no cure:
twenty to thirty pairs still disagree by more than a degree, and one good frame beside such a
place lost 3 dB. The numbers above are from before the gyroscope was used.

### Started from the tracker instead (2026-12-29)

The same walk, its poses begun by the tracker of `../boardless` and not by COLMAP's mapper, the
lens of `phone.py` and the laser's plane by it, all solved with the ranges and the gyroscope:

- **Two starts, one solution.** From COLMAP's cameras and from the tracker's, 5 cm off by
  drift, the same solve comes to the same cameras: 0.2 mm apart (median), 2.2 mm at 90 %.
  All 831 frames have a place, COLMAP's mapper gave 791 one.
- The first splat's cameras were wrong by more than 3 cm or 1.5 degrees in 66 frames, up to 25 cm,
  most of them before one blank wall. Against the gyroscope 71 pairs of frames were
  over 1 degree off; now one is.
- Every third of those 66 frames kept back, in short trainings on the old cameras and
  the new: 36.0 and 37.3 dB (+1.3, sure to 0.3), the depth at 90 % 33 and 13 mm off the laser. On the
  fifty frames spread over the whole walk nothing changed (30.76 and 30.86 dB).
- The full training on the new cameras: 32.7 dB, the worst frame 22.1, the depth 10.6 mm off the laser
  (median), 21.2 at 90 %, by the same fifty frames as the numbers above: no better on the whole. A
  hole in the ceiling is closed and the window's edge is straight; the dark smears on the white
  wall beside it are still there, one of them plainer: [no shadows](#why-the-older-splats-are-dirty), as it turned out.
- What mends the wall is the solve with the gyroscope, whichever start it has. The tracker saves
  the mapper's 20 minutes and places the frames the mapper gave up.
- The lens found from every frame of the calibration film has its focal length 1.4 % shorter
  than the one from 49 views, and the plane found with it gives ranges 1.4 mm off on the board
  up to 1.4 m. The old plane with the new lens would be 5 mm off: the two go together.

### What the training needed

Found the hard way: three long runs were worse than one of 3 minutes until this
was right. Compare a change by a short run (`--name try --steps 4600 --half 1
--cap 700000`) before a long one, on the same poses: with other frames placed,
others are kept back, and the averages cannot be compared.

- MCMC's noise is off. It grows with the square of a point's size; in metres it
  throws the big ones off the walls, and they hang as a fog before the lens. No
  point is larger than 8 cm for the same reason.
- The pull on opacity and size acts only on what a frame sees. Adam gives it the
  full step where no picture answers, and places filmed seldom fade into holes.
- A frame's gain is worked out, not learned: a frame comes up some fifteen times
  in all, too few to learn it. One for the three colours.
- The light's fall with the distance is fixed (r^-0.58). Left free it follows the
  errors of the depth down to nothing.

## Files

| | |
|---|---|
| `common.py` | The work folder, the camera, COLMAP's model as text |
| `relens.py`, `from_walk.py` | The start from `../boardless`, above |
| `turns.py` | The turns between frames by the gyroscope of the recording |
| `gsplat_msvc.py` | gsplat on Windows |
| `on_cloud.py`, `start.py`, `light.py`, `scene.py` | The splat on top of a finished room: the training, what it starts from, the light of the moving lamps, the room and its pictures read |
| `made_up.py`, `test_on_cloud.py` | A made-up room, walked and filmed under a moving lamp, with the truth beside; the tests on it. What reads the room needs no card, the rest some minutes of one |
| `test_splat.py` | The steps before the training on a made-up room, one wall of it blank; needs no graphics card, half a minute |
