# A room as a splat, from one walk with the flash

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

## Before the walk

- **Switch off screens and lamps.** They glow through all the 33 ms of the
  exposure, the flash lasts 2: near them a moving frame shows everything twice,
  and a screen's picture changes. `screens.json` only limits the damage.
- Go slowly, sideways along the walls, each place from two or three sides.
- At a blank wall keep something with a pattern in the picture. The path breaks
  there; `poses.py` takes more frames from the film round the gap and joins the
  pieces.

## What it is worth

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
the distance, without shadows.

## Where the pictures mislead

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

## Started from the tracker instead (2026-12-29)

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
  wall beside it are still there, one of them plainer: likely shadows, which the light as
  it is modelled has none of.
- What mends the wall is the solve with the gyroscope, whichever start it has. The tracker saves
  the mapper's 20 minutes and places the frames the mapper gave up.
- The lens found from every frame of the calibration film has its focal length 1.4 % shorter
  than the one from 49 views, and the plane found with it gives ranges 1.4 mm off on the board
  up to 1.4 m. The old plane with the new lens would be 5 mm off: the two go together.

## What the training needed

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
| `test_splat.py` | The steps before the training on a made-up room, one wall of it blank; needs no graphics card, half a minute |
