# Two phones on one mount

Python on a PC for the scanner of two phones ([docs/TWO_PHONES.md](../../docs/TWO_PHONES.md): the design, the words, the
formats): its calibration, a check of a phone before it becomes the second one, and rendered scans with the truth beside
them, to try the rest on.

```
python -u calibrate.py <pair capture> [<pair capture> ...] --out <calibrations>/two
python phone_check.py http://PHONE:8080 [--readouts 29.65 20]
gpy synth.py <folder> [--what scan|calib|room] [--seconds 60] [--one] [--two <calibrations>/two]
python evaluate.py <folder> "two phones=<folder>.replay/joint" "one phone=<folder>-one.replay,<folder>-one"
python -m pytest test_pair.py
```

numpy, scipy and opencv-python; `synth.py` wants torch and imageio-ffmpeg (or ffmpeg on the PATH) too, the tests only without `-k "not rendered"`. `gpy` is
any Python with torch for the graphics card; without a card a picture takes seconds.

## What is here

| File | |
|---|---|
| `calibrate.py` | From a film of the board, then of the laser's line on it: both lenses and sensors, where b is in a, the laser's plane |
| `phone_check.py` | Whether a phone will do, a line for each thing, and what frame rate the pair gets |
| `synth.py`, `scene.py` | What two phones film of a scene that is known exactly, as a pair capture, and the same scene for one phone |
| `evaluate.py` | A cloud and its poses against that truth, as a table |
| `test_pair.py` | The parts on exactly known data |
| [`half-rate.md`](half-rate.md) | What filming at half the frame rate does to the tracker, on recorded films |

## The calibration

The film: a minute and more of the bare board from all sides with the LEDs, the board lying still, then the laser's line
drawn over it for half a minute, near and far, tilted and turned. In one film or in two one after the other, with the phones
left as they are.

1. **The board in the pictures**: corners and the laser's line in every lit frame of both.
2. **Each phone by itself**: `../boardless/phone.py`: its lens, how its sensors sit and how late they are.
3. **Both together.** Averaged pairs of the two board poses only begin it: such a mean can be half a millimetre off. Then the
   mount's pose at each flash, both lenses, b's pose in a's camera and the real place of each corner of the board are found at
   once from both phones' corners. So one print, bent as it is, is held against both cameras.
4. **The laser's plane** in a's camera from both phones' views of the line at once, on the board as it really lies, a pixel's
   error weighed by what it is worth there. Each phone's `laser_plane.json` is that one plane in its own camera.

How it knows whether it is any good, and what is refused, always with a sentence that says what to do:

| | Refused when |
|---|---|
| Each phone saw the board | in under 30 % of its pictures, or only in the middle of its picture (16 of 24 parts) |
| A phone's lens | over 0.7 px |
| Both saw the board together | at fewer than 150 flashes |
| **The clocks.** The flash says which two pictures are of one moment. Both gyroscopes feel the same turning: with each one's own delay taken off they must say the same | over 12 ms apart. A flash counted wrong would be 66 |
| **The mount held.** b's pose from each eighth of the film alone | over 0.12 deg or 0.8 mm from the whole |
| **They agree.** A wrong pose of b shows in no single flash, only in that both together fit worse than each phone with itself | over 1.3 times and 0.05 px worse |
| `held_out_px`: every fifth stretch of the film takes no part, and is asked | over 0.6 px |
| `sure`: twice the spread with each eighth of the film left out in turn, all three directions together; twice, for what the whole film shares does not show in it | over 0.1 deg or 0.8 mm |
| The laser's line | one phone hardly sees it; all at one distance; not one plane; the two phones' own planes over 0.3 deg or 0.6 mm apart (`apart_*`, in mm in the middle of where the line was drawn) |

How good it is, on two rendered films of 60 s (`synth.py calib --what calib --seconds 60`: 40 s of the board, 20 s of the line), against the truth
(`evaluate.py calib --two <its result>`): with the room's light a fifth of the flash's in the pair's 66 ms, as the rendered films have it, and in a room half
as bright. **No real pair has been calibrated yet.**

| Off by | A fifth | A tenth |
|---|---|---|
| b in a, turn | 0.032 deg (`sure` 0.021) | 0.024 deg (0.020) |
| b in a, shift | 0.09 mm (`sure` 0.10) | 0.05 mm (0.09) |
| The distance between the cameras, of 179.5 mm | +0.05 mm | +0.02 mm |
| The laser's plane at 350 mm | 0.02 mm, 0.007 deg | 0.001 mm, 0.003 deg |
| Points by both phones' rays, among each other | 0.013 mm, the size 0.006 % | 0.007 mm, 0.003 % |
| The corners in the pictures against the truth, median | 0.18 px | 0.12 px |

b's turn and the middle of its lens stand in for each other: what is wrong with both is nearly gone in the points. What is left comes from the room's light,
which smears each corner to one side as the hand moves: a dark room is worth more than a longer film. It took about a minute with four processes.

## The rendered scene

The board is the one of the recorded scans, bent by a millimetre and more; on it a body with two steps, a slot 12 mm wide and
43 deep, a lid that hangs over and two cylinders; a table with things on it, or a room of 4.2 by 3.6 m. The mount is the one
of [`cad/two-phones`](../../cad/two-phones): 180 mm between the lenses, each turned in by 12 deg, b's lens 10 mm further forward, the laser midway; each
part a little off, by the seed. The lenses are two A23's. The hand goes round the body once in 80 s, a little slower than in the recorded
scans (32 mm/s and 8 deg/s at the median, for 45 and 10), with quick moves in between and a tremor.

A frame is lit by one flash of 0.3 ms: one moment for all rows. The room is as bright for all: a tenth of the flash's light in the 33 ms that one
phone at 30 frames a second is open, a fifth in the 66 of the pair. It is smeared over the exposure and the rolling shutter. The laser's line is as thick and as bright as in the recorded films, grainy, and hidden where
the body shades it from the laser or from the camera. Against the truth the corners found are 0.09 px off at the median for one phone and 0.18 for the pair, 0.04 without the room's light;
in the recorded films they agree to 0.12 among each other. The films are H.264 with as many bits a picture as the phone's.

Not in it: blur from the lens being out of focus, light that goes from one surface to another, shiny things, the laser's glow in the lens, a
rolling shutter's flash that misses rows.

Beside the captures lie `truth.npz` (the rig's true pose at each flash, `R` and `t`, board to a's camera in the engine's board
frame; `R_b`, `t_b` for b's; `b_in_a_r`, `b_in_a_t` at each flash, for `--slip`), `truth.ply` (samples of the surface with
normals; `part`: 0 board, 1 body, 2 the rest; `mm2`: what each stands for; `seen_a`, `seen_b`: that camera saw it; `lit_a`,
`lit_b`: it saw it when the laser passed over it), `two/` (the true calibration) and `engine.json` (the engine's settings).

`a/engine.jsonl` holds what an engine would have been given, frame by frame, and when the scan ran, but not what it answered:
`easyscanner-host replay` follows it, and says at every frame that the answer is another. So a rendered scan is run through the host:

```
easyscanner-host replay-pair <folder> --out <folder>.replay --script scan --config <folder>/engine.json --sidecar-meta --boardless --calibrations <folder>
easyscanner-host replay <folder>-one --out <folder>-one.replay --boardless <folder>-one/two/a/boardless.json --adjust end
```

With one phone it has to be the log: `replay --script` does not read the flash from the film's records, and without it no frame is one moment.
