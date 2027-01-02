# A net's depth on an object

A room is built from a net's depth put right by the laser ([scantool/](../../scantool/README.md)), an object from the laser alone, its
holes closed by a smooth sheet ([postscan/](../postscan/README.md)). Would the net's depth close them better? Laser points were taken away
from finished scans, and what they had shown was held against what each source makes of the gap. A check, not a feature: nothing here is
used by the product.

**Yes, between and beyond the lines of a scan that is short of them; no, for the holes a thorough scan is left with.** What the laser
missed on the finished scans of the car, the pictures hardly show either: it is mostly the side the thing lies on.

## What came out

Three scans of a toy car taken apart (the whole body, the dark flat chassis, the hollow shell), 33 layouts of gaps, 440 000 hidden points:
median and 90 % of their distance from the surface, mm. Two halves of the laser's own passes are 0.07 apart.

| Width of the gap | 5 mm | 10 mm | 20 mm | 40 mm | a twentieth of the passes left |
|---|---|---|---|---|---|
| a. smooth sheet, as today | 0.47 / 2.2 | 1.10 / 5.7 | 2.40 / 12.8 | 4.99 / 25.5 | 1.63 / 12.2 |
| b. postscan's stereo, where its check lets it in | 0.37 / 2.0 | 0.44 / 3.9 | 0.71 / 12.5 | 0.82 / 22.5 | 0.49 / 3.1 |
| c. net, one size and shift for a picture | 0.82 / 2.9 | 0.80 / 3.7 | 0.82 / 3.0 | 0.78 / 3.2 | 0.83 / 2.4 |
| d. net tied to the lines about the gap | 0.34 / 1.3 | 0.48 / 2.1 | 0.61 / 2.3 | 0.68 / 2.7 | 0.60 / 2.0 |
| e. a, b and d by their expected error | **0.29 / 1.2** | **0.37 / 2.1** | **0.45 / 2.0** | **0.54 / 2.5** | **0.42 / 1.6** |

| Distance to the nearest line left | 1.2 to 2.5 mm | 2.5 to 5 | 5 to 10 | 10 to 20 | over 20 |
|---|---|---|---|---|---|
| a | 0.47 / 2.0 | 1.09 / 3.8 | 3.08 / 9.4 | 6.18 / 15.0 | 12.3 / 35.3 |
| b | 0.34 / 1.8 | 0.48 / 3.2 | 0.67 / 8.1 | 0.85 / 12.5 | 8.5 / 32.1 |
| d | 0.32 / 1.2 | 0.48 / 1.6 | 0.70 / 2.7 | 0.78 / 2.8 | 0.84 / 4.7 |
| e | 0.27 / 1.1 | 0.38 / 1.5 | 0.50 / 2.3 | 0.55 / 2.4 | 0.71 / 4.6 |

- d and e were nearer than the smooth sheet in all 33 layouts, d with 0.44 of its error, e with 0.30. The first 15 layouts and the 18 with
  other bands and spots say the same.
- A pencil case with 40 mm bands: a 2.1 / 8.3, b 0.6 / 3.6, d 0.24 / 1.8, e 0.20 / 0.9. A rendered box, its flat sides printed all over: a
  0.8 / 7.6, b 0.02 / 0.3, d 0.08 / 0.3; there nothing beats stereo.
- **Stereo is the better one of the two where it has a surface** (0.17 mm half, on 80 % of the body and of the chassis, told nothing of the
  laser). It fails by not being there: its own check kept it out of most layouts of the hollow shell and of one of the chassis, and there the
  smooth sheet stays. The net is always there. Hence the blend.
- **Edges and hollows** are the net's weak places too: 2.5 to 10 mm from a line 0.46 / 1.7 on flat ones, 0.91 / 3.5 at edges, 1.6 / 3.3 in
  hollows; the smooth sheet has 1.5 / 7.0, 2.7 / 11.0 and 2.3 / 5.4 there, the blend 0.34, 0.72 and 1.3. The net in dark places 0.62, in
  glossy ones 0.95.
- **The larger net is the worse one here** (15 layouts). DA3METRIC-LARGE, one picture at a time, is 0.45, 1.1, 1.1 and 1.6 mm off in the
  four widths, tied as d; DA3-BASE, shown five pictures with their poses, 0.36, 0.59, 0.63 and 0.71. By its own metres METRIC takes the car
  to be four to five times as far as it is, BASE is within 6 %. In a room it was the other way about.
- The tie of the room's session (`close`) and the kriging (`tied`) are equally good.
- **Each knows its own error** well enough to be weighed: learnt from the other scans, 70 % of the net's errors and 67 % of the blend's are
  within the expected size, some 90 % within twice it (68 and 95 would be right); the surest third is 0.3 mm off, the least sure 1.0. The
  smooth sheet: 65 %, 0.6 and 6.3 mm. Stereo's errors have the expected size too, but which of its points are the worse ones it does not
  know (rank correlation 0.08; the net 0.47, the blend 0.51).

## Real holes

What a second scan of the same thing saw, and the first had no line within 2.5 mm of:

- **Of the finished scans of the car next to nothing of that is in the first scan's pictures** (three or more of the hundred that show the
  whole object): of the body, standing on its wheels, none, of the chassis 1 %, of the shell 15 %. Where the laser does not get, the camera
  mostly does not either, and neither stereo nor a net can tell what is there. Turning the thing over is what helps, as the passport says.
- **A pencil case, whose first scan was broken off**: 44 % of what was missed is in the pictures. Both ends had no line at all, up to 45 mm
  from the nearest; the two scans lie on each other to 0.1 mm.

| | One end | The other |
|---|---|---|
| smooth sheet | 11.7 / 28.3 | 15.3 / 29.9 |
| stereo | kept out by its own check | kept out |
| net, blend | 1.1 / 5.8, 1.3 / 5.8 | 4.7 / 18.6, 4.7 / 18.6 |

  The smooth sheet cuts both ends off. The net gives the first its true corner; of the second it has 15 mm, for the pictures were cut to the
  part of the case the laser had found, and there they end. To follow an object past its lines the cut has to grow with what the net shows.

## The two smaller questions

- *Object against table where no line passed*: by the height the net gives, all of the object is told as object, and so is 30 to 50 % of the
  table 15 mm about it. In the averaged surface that is a skirt of a millimetre or two about the foot. Good for "here is something", not for
  an outline.
- *Where to go next during a scan*: with a twentieth of the passes the net tells which way the surface not reached yet faces to within
  30 degrees on 92, 79 and 66 % of it (body, chassis, shell); the smooth sheet on 79, 36 and 13 %. So it would help the guide.

## What it would take to build in

The way in is there: `mesh.build(extra=...)` takes stereo's points today. Needed are the cut pictures and the net's turn (some 45 s for a
hundred pictures on an RTX 2060 SUPER, 3 GB; stereo takes 7 to 8 minutes there), the tie and the average (seconds on a card), and

- a check of its own on lines kept back, as stereo has;
- places from the net marked as such, with their expected error, neither measured nor guessed;
- the skirt cut off at the foot, and the small steps looked at that the mesh gets on flat sides when points are added beyond its outline;
- stereo let in place by place by its error, not for the whole scan or not at all.

It pays for quick scans, a first model while the scan runs, and as a guide; not for a scan the guide has already led all the way round.

## How it was done

- The hidden points had no say in the surface left, in what pictures were put right by, nor in the errors learnt. The poses are the board's.
  What each frame's line was shifted by in postscan was left as it was, found with all points: found without the hidden ones it
  moves the rest by 0.03 mm.
- The truth is the surface of all points, where two halves of the passes agree within 0.6 mm; 6 to 15 % of the car was left out by that.
- Bands and spots of each width, and whole passes; the distances are to the finished mesh, for c to the averaged surface.
- Pictures: about a hundred with the whole object in them, those first where the line lay beside it (half of the body's and the chassis's,
  few of the others'); a line on it was painted over. The camera turned to the object's middle and cut to 504 pixels, 2 to 4 of them a
  millimetre.
- Stereo was not told where the laser's surface is, only the object's box and outline.

## To run it again

`gpy` is a Python with torch, OpenCV, Open3D, SciPy and scikit-image; `WORK` a folder outside the repository with `scans.json`
(`common.py` says what is in it).

| | |
|---|---|
| `gpy pictures.py WORK` | About a hundred pictures of each scan, the line painted over, cut to the object |
| `python cards.py WORK CARD metric`, `base`, `stereo` | The nets and the stereo, on a card of another machine; `cards.py` says what `CARD` is |
| `gpy trial.py WORK` | The gaps, the smooth sheet, the nets put right. The tables stand on `--only` all `bands`, `spots-10-0`, `spots-20-0` and `passes-0-0` for the car, `bands-*-0` and `passes-0-0` for the others |
| `gpy blend.py WORK` | Stereo, the net and the blend in postscan's mesh |
| `gpy judge.py WORK` | The tables |
| `gpy show.py WORK SCAN LAYOUT` | A picture of one layout |
| `gpy holes.py WORK SCAN` | Real holes beside a second scan |
| `gpy outline.py WORK` | The object against the table, and where to scan next |
