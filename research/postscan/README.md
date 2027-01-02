# After the scan

Python on a PC: from the film of a strobed scan ([docs/CAPTURE.md](../../docs/CAPTURE.md)) to a cloud, a textured model
and a page that says whether the scan is any good. Nothing is asked and nothing is judged by eye: every choice is made
by a number measured on data kept back from it, and where a step does not help it is not taken.

```
gpy postscan.py <capture>                  the model: .blend, .glb, colours, cloud, passport
gpy postscan.py <capture> --level cloud    the cloud, the map of gaps and the passport only
gpy postscan.py <capture> --level full     stereo of the same frames too: fills what the laser missed, checks the rest
gpy postscan.py <capture> --fill           stereo only where the laser did not reach: a minute or two instead of ten
gpy gaps.py <capture>                      in a minute or two: what was missed and where to stand to get it
gpy sofar.py <folder>                      the same of a scan that still runs, from its live points: for the guide
gpy postscan.py <capture> <capture>        scans that go on with each other, board and object untouched in between, as one
gpy join.py <A.post> <B.post> --out <dir>  two scans of an object, turned over in between, into one model
gpy join.py <part.post> <whole.post> --out <dir> --whole    a thin part and the whole thing it belongs to: the car's body alone from inside, the car from outside
gpy passport.py <folder>                   the page again
gpy curve.py <capture> --to <dir>          the camera's curve from light to video, out of a film with flashes of two lengths or more
```

`<capture>` is one phone's or [a pair's](#two-phones).

The board, the lens and the film are read and solved by [`../shared/`](../shared/__init__.py), as in the tracker's programs.
[`../lines/strobed.py`](../lines/README.md) asks `sofar.py` during a scan, runs `gaps.py` after each and `postscan.py` when asked to.

`gpy` is `D:\tools\gpu-kit\gpy.cmd`: Python with torch for the graphics card, OpenCV, Open3D, SciPy, scikit-image and
numba. The colours and the stereo need an NVIDIA card with 6 GB free; the cloud and the gaps need none. Blender makes
the scene. Results go to `<capture>.post`. A step that is done is not run again, unless
the film's part or an earlier step has changed (`--again` runs all).

**It needs the strobe.** Frames are taken as seen at one moment, which only the flash makes true; a scan in steady light
is refused.

## What comes out

| File | |
|---|---|
| `passport.html` | good, scan more, or unusable; the numbers, pictures, what the program decided |
| `gaps.png` | what is missing in red on a frame of the film, an arrow for each place to stand |
| `cloud.ply` | the object's surface as the laser measured it, board frame, mm, the engine's layout |
| `model.blend`, `model.glb` | real size, standing on z = 0, colours packed. In the .blend the node "Show guessed" at 1 paints in red what nobody measured |
| `colour.png`, `guessed.png` | the texture, and the same map of what was guessed |
| `report.json` | every number and decision |

## How it works, and what judges each step

| Step | Does | Kept if |
|---|---|---|
| poses | every frame's pose, the corners' real places on the bent sheet, the lens | the lens is refined only if a fifth of the corners, kept back, says so |
| | frames the board gives no pose of: by the tracker that went on without it ([boardless/](../boardless/README.md), the log beside the capture or `--poses`), brought onto the board as solved here by the frames that have both | on stretches kept back, as long as the longest gap, the tracker is within 0.8 mm at the median and 1.5 in 95 of 100; frames in which it only repeated the board's pose do not count |
| surface | the laser's sheet fitted on the board | kept back stretches of frames lie better on the paper than with the phone's calibration |
| | each frame's line shifted until it lies on the paper | the object, which had no say in it, gains |
| | passes averaged along the normal, wide on plain places, narrow at edges | |
| mesh | closed (Poisson); flat underside where the object stands: inside its lowest outline and under the rest of it, except where paper was seen; nothing where the camera looked through, nothing outside the hull of what was measured | |
| stereo | PatchMatch with the laser masked out | in blocks where it was not told of the laser's surface it finds the same one: 0.3 mm off at most on average, six places of ten within 1 mm |
| joining | every way the second scan may have been put down is tried | what both measured agrees, nothing contradicts, and the next way is clearly worse (or the colours tell them apart) |
| | the second scan is eased onto the first along the normals, by as much as they are apart round about, so that no step is left where one ends | |
| | if that fails, as the other side of a **thin part** (`thin.py`): laid so that it runs evenly behind the first, with its lowest place on the paper the first scan saw | a fifth of one side has the other behind it at an even depth, what both saw agrees, neither lies where the other's camera looked through, and the next way is far worse (`--best`: taken all the same, for a chassis with its wheels fits both ways round) |
| | a thin part is given one skin round both sides, without the carving, which eats walls of a millimetre; rims that no scan saw stay open | |
| colour | the lamp's place found on the white paper, its light and shadows undone | light on kept back frames is told better than by a lamp at the camera |
| | where the flash was longer in one frame than in the next: brightness divided by its length, each pixel counted by how well it was lit ([below](#flashes-of-several-lengths)) | counted so, a fifth of the frames that had no part in it are told better by the rest |
| | frames laid on each other by the picture | a third of the frames that had no part in it is then more like the texture |
| | 2048 texels, or 4096 | the halves agree on finer detail than 2048 can hold |

What is guessed is always guessed the same way: the underside is flat, a hole is closed smoothly, colour is carried over
from beside it. Wires, rings and other parts thinner than 3 mm that stick out are left out, and the passport says so; of two
scans joined, what they measured of such a part stays.

## Flashes of several lengths

The flash may be regulated during a scan, or short and long in turn: the short one shows what is white and near, the long one what
is black and far. The log has `flash_ns` for every frame, and the colour step (`exposure.py`, `texture.py`) goes by it:

- The lamp found on the white paper is that of **one millisecond**; each view has it for as long as its flash was. What the room
  gives, however long the flash is, is found beside it; one length alone cannot tell the two apart.
- A pixel with **any** channel at its end is burnt, hue and all, and so is what lies within two pixels of it. It counts for next to
  nothing, but not for nothing: where every frame is burnt it is still the best there is. `colour_only_burnt` in the report is the
  share of such surface.
- Any other pixel counts by its noise: the same few levels are a tenth of what is dark and a hundredth of what is bright.
- For the pictures, a short and a long flash from one place are two views; both are taken.
- **Black and white are the film's own.** The phone writes 16 to 235 and calls it the full range, so nothing opens it out: white is
  never more than 235, and black is not 0. `exposure.ends` sees it by where the numbers pile up. Read as if black were 0, printed ink
  came out at 10 to 15 % of the paper, read right at 6 to 7 % (a real film, 2026-12-29).
- **Two phones** have each a black, a white and a curve of their own: the curve from the phone's own `calibration/`, else found among
  its own frames. `--curve` is taken for both. `curve.py` is asked for one phone at a time, `<pair>/a` and then `<pair>/b`.

A film with one length comes out as before, its black taken for 0 too: what is dark comes out too bright then, a blue case by a third to three quarters, printed ink by twice. `--by-exposure` asks for the same weighing there; it is taken only if it tells frames
kept back better.

**The camera's curve.** A phone does not draw as a screen asks for: it lifts the middle and softens both ends. `curve.py` finds
what it does from frames next to each other whose flashes differ by a known ratio (Debevec and Malik, 1997), on the paper and
the ink of the board, and writes `camera_curve.json`. Of every five pairs of frames one chooses how smooth the curve is and one
judges it; it is written only if it tells the numbers in that last fifth better than a screen's curve does. `postscan.py` takes
it from `--curve` or the capture's `calibration/`, else finds it in the film itself where the flashes differ, else takes a
screen's, as before. A new capture does not get it from the calibrations by itself yet: the host copies only the files it knows.
`curve.py` warns where the light found differs from pair to pair: then the phone bends its curve to each picture, and no single
curve is right.

**The room ([`../../scantool/`](../../scantool/README.md)) does not know of this yet.** With flashes of several lengths its grid
would mix bright and dark pictures as they are. What would have to change there: `Room.add` (`fuse.py`) averages the video's
numbers, and should average `Curve.light` of them divided by the frame's milliseconds, by `worth`, with burnt pixels kept out
like the laser's line is; the colour goes back to a screen's only on the way out. `Pictures.detail` (`skin.py`) asks the nearest
and straightest picture for what is fine: its choice wants the same two factors, or a burnt picture is asked and tells of no
detail at all. `build.py` has to hand both the frame's `flash_ns`.

### Later: light from several sides

The owner wants flashes from several directions in turn, to read a surface's relief: scratches, grain, print, all finer than the
laser's line. None of it is built. What the colour step would need:

- **A lamp for each direction.** `Baker` already takes a lamp for every view, and shadows are drawn from that view's own lamp, so
  several fit in. `find_lamp` would run once for each direction, on the frames which that direction lit, and the log must say which
  outputs were on in a frame. Each needs a dozen frames that show the paper; how strong they are to each other comes with it.
- **Shading as information.** Now it is undone: the light is divided by the cosine to the mesh's normal, `even` smooths away what is
  left, and `average` throws out what disagrees with the rest. A groove lit from the left and then from the right is just such a
  disagreement. The brightness must be kept for each texel and each lamp, before any averaging, and `even` must not be fitted per
  direction, or it swallows the slope.
- **Photometric stereo on the laser's surface.** With three or more directions a texel's brightnesses give its colour and its normal
  by least squares (Woodham, 1980), shadowed, burnt and shining ones left out. The lamps are near, so direction and distance differ
  from place to place: the mesh gives both. The laser stays right about the shape on the whole, and the normals only add what is
  finer than its line (Nehab and others, 2005): a normal map for the model, or the mesh itself moved by some tenths of a millimetre.
- **Frames that lie on each other to a fraction of a pixel.** `align` compares pictures by their fine detail, and under light from
  another side that detail changes. It would have to compare frames of one direction only, or the frontal flash's.
- **Every direction in what is read.** Of a film with more than 4000 lit frames `Capture` takes every third, or fifth: with three
  directions in turn that would be one of them only. The step must not share a divisor with the cycle.
- **A judge.** As everywhere here, data kept back: leave one direction out and tell its pictures from the others.

## The numbers in the passport

They say how far the measurements agree with each other. Whether they agree with the object only calipers can say
([research/lines](../lines/README.md); `size.py` there reads `cloud.ply`). The scale is the board's square: a print that is
off by a percent makes a model off by a percent. The limits are in `passport.py`; they were set on two scans of one
object (2026-12-28) and will want moving when there are more.

## Two phones

```
gpy postscan.py <pair>       the folder with pair.json, a/ and b/ in it
gpy postscan.py <pair>/a     one of the two alone: each is a capture of its own
```

Two phones on one mount, the laser between them, both lit by the same flashes ([docs/TWO_PHONES.md](../../docs/TWO_PHONES.md)). A pair's
capture goes wherever one phone's does: to `gaps.py`, several after each other, one of the two phones going on alone among them. Each phone
has its lens, its picture's size, its white and its tracker's log. **No pair of phones has been filmed yet: all of this ran on made up films only.**
With one phone the results are what they were.

| Step | With two |
|---|---|
| poses | A flash has one pose, from the corners in both pictures. One in which a single phone saw the board gives the other its place; seven corners in each are enough together. Where b's camera is in a's is solved along with it (`pair.py`), held by the calibration as far as that is sure of itself; without one (`"rig": null`) eight flashes in which both saw the board do. The lenses are refined for both or for neither |
| | a flash given a wrong number, whose pose fits one of its two pictures only, is taken as two |
| | the board in neither: each phone's tracker is judged against the board by itself, as with one phone, and what is left of the two is one pose, each weighed by how well it did; none where they are more than 3 mm apart. Tested on numbers only, on no film |
| surface | one sheet of light, fitted to what both see of it on the paper; the points of both in one cloud. How far one phone's surface lies from the other's stands in the passport: 0.4 mm and more is a lens or a mount that is wrong |
| gaps | A place counts as seen when either saw it. The place to stand is for the middle between the phones, held side by side on a level: what either sees from there and the laser reaches |
| stereo | at the level `model` already, but only where the laser did not reach (`--fill` does the same with one phone) |
| colour | each phone's lamp and white from the paper in its own pictures; then both brought to one colour on what both see |

Refused: two phones of which nothing tells how they stand to each other, and the laser's line lying across the pictures of the one and
standing in the other's.

### What it is worth

Measured on `synth.py --pair` (2026-12-30): a plate of 100 x 70 mm with three posts on it, one round about it with 360 flashes, lenses, mount and laser
calibrated a little wrong, two frames of a hundred lost and of as many the flash not known; the phones 160 mm apart.

| | One phone, 360 frames | The two, 360 flashes | One at twice the frame rate, 720 frames |
|---|---|---|---|
| camera's place, median / 95 %, mm | 0.035 / 0.079 | 0.025 / 0.053 | |
| frames placed where a picture shows 0 to 15 of the board's corners | 20 % | 62 % | |
| of the body reached by the laser | 55 % and 56 % | 68 % | 74 % |
| cloud off the body, median / 95 %, mm | 0.14 / 0.37 | 0.14 / 0.35 | 0.14 / 0.34 |

**Two phones at 15 frames a second are no quicker than one at 30**: there is one line, and where it passes rarely twice as many of its passes beat a
second look at each. What the second phone brings is what one camera cannot see from where the hand can be. By what is lit and in sight alone
(`synth.py - --reach`, 900 flashes, the phones 180 mm apart), of the same body:

| The way about it | One phone | Two | One at twice the frame rate |
|---|---|---|---|
| from one side | 47 % | 65 % | 48 % |
| a quarter round | 65 % | 74 % | 67 % |
| half round | 80 % | 84 % | 83 % |
| all round | 93 % | 98 % | 100 % |

An L-shaped bracket, which hides little of itself, a quarter round: 63 % each way.

**The mount** by its calibration or by the film, from the same scan. The calibration was made with lenses that are a little off, as a real one is:

| | b's place in a off by | Poses off at the object, median |
|---|---|---|
| held by the calibration as sure as it is, more loosely once the lenses are refined | 0.001°, 0.004 mm | 0.02 mm |
| the same without the "more loosely" | 0.21°, 0.47 mm | 0.52 mm |
| held fast at the calibration | 0.40°, 0.47 mm | 1.1 mm |
| no calibration | 0.002°, 0.010 mm | 0.02 mm |
| b saw the board in 12 flashes only: with the calibration / without | 0.010°, 0.05 mm / 0.013°, 0.07 mm | 0.04 / 0.06 mm |

So the film finds the mount better than any calibration, as soon as a few flashes show the board to both; the calibration is for when they do not.
The passport says when the phones have moved on the mount since.

**Stereo.** The two pictures of one flash, put into every search beside those of other moments, changed nothing: as much reached, the same error. The poses are
good to 0.02 mm already, so a distance known exactly adds nothing. Left out. What did help, with one phone as with two, is to search only where the laser did
not reach, by every second pixel, in the few dozen views that show it (the times with other work on the machine):

| | Time of the search | Surface guessed, before and after | Worth going back for, cm² |
|---|---|---|---|
| a toy car, one phone, real film: `--level full` | 11 min | 19 %, 18 % | 31, 30 |
| the same, `--fill` | 1.2 min | 19 %, 16 % | 32, 27 |
| the three posts, two phones, by itself | 1.3 min | 34 %, 25 % | 53, 33 |

Of the posts' model half lay within 0.31 mm of the truth before and within 0.27 after, nine tenths within 1.1 and 1.0.

The colours of the two, one drawing white as 0.86, 0.72, 0.6 of the other, came out within 1.3 % of each other by the paper alone, and are brought together from there.

## Checked on

Bodies whose truth is known, scanned in the computer: a bent board, a lens and a laser calibration that are off, noise, a
real film codec (`synth.py`, 800 frames each, 2026-12-28).

| | Truth | Came out |
|---|---|---|
| box, between flat sides, mm | 90.02 x 60.05 x 40.10 | 90.0 x 60.0 x 39.9 |
| cloud against the box | | +0.07 mm on average, 95 % within 0.27 mm |
| model where measured | | +0.06 mm, 95 % within 0.43 mm |
| colour | | 0.99 of the true brightness, half of the places within 5 % |
| place of the lamp, mm from the camera | 130, 87, 64 | 130, 87, 61 |
| the box and the same turned over, joined | | 180 degrees, 0.10 mm apart; 1 % guessed instead of 8 and 10 % |
| a tray with walls of 1.5 mm and a floor of 2.2 (points with noise, no film), turned over, joined | | 0.1 mm off its place at the worst corner |
| L-shaped bracket, volume from noisy points | 185.7 cm3 | 185.7 cm3 |

Real films: two scans of one pencil case. The complete one comes out "scan more" with the far end in red and the first
arrow at it, which is the end that really was not filmed. Stereo, where it was not told of the laser's surface, lay
0.01 mm from it on average, nine places of ten within 1 mm. The other the phone had given up on (0 points confirmed); here
half of the case comes out, and both ends that are missing are found. **No real object measured with calipers has gone
through yet.**

Real pairs for `join.py`: a toy car 98 mm long, powdered, scanned whole and taken apart (2026-12-29). One scan says nothing of
how true another is, only how far they agree.

| | Way | Came out |
|---|---|---|
| the car, and the car turned over | as solid things | 0.22 mm apart, 3.5 % guessed |
| the seats from above and from below | refused as solid, then as a thin part | closed, 1.8 % guessed |
| the body alone from inside, and the car | `--whole` | 4 % guessed, some rims open |
| the chassis alone, and the car turned over | `--whole --best`, for it fits both ways round | right way round; the wheels are not whole |

Eight pairs that do not belong together were refused.

Colours under several lengths of flash (`synth_flash.py`: a box of six known colours, white beside black, 60 views from 220 to
400 mm, a phone's curve, noise and compression; 2026-12-30). The error is CIEDE2000, half of the places are within it; in brackets
the brightness of white and of black against the truth:

| Flash | As if it were constant | By its length and by exposure, a screen's curve | The same with the camera's own curve |
|---|---|---|---|
| 0.15 ms | 1.7 (1.00, 0.81) | 1.7 (1.00, 0.81) | 0.5 (1.01, 1.01) |
| 0.3 ms, burnt in 43 % of the views | 1.8 (0.93, 0.84) | 1.7 (0.99, 0.88) | 0.6 (1.01, 1.02) |
| 0.6 ms, burnt in all | 2.8 (0.67, 0.94) | 2.0 (1.04, 1.10) | 0.9 (1.01, 1.08) |
| regulated | 8.7 (0.58, 0.49) | 1.7 (1.03, 0.85) | 0.5 (1.01, 1.01) |
| 0.15 and 0.6 ms in turn | 13.9 (1.18, 1.98) | 1.4 (1.01, 0.85) | 0.5 (1.00, 1.00) |
| regulated, half and double in turn | 7.1 (1.11, 1.15) | 1.4 (1.06, 0.89) | 0.6 (1.01, 1.03) |

Only the row "in turn" was measured again after the smooth gain had stopped asking burnt places, which had cost it 0.2; the others with
burnt views should gain too. The camera's curve does more than the way to flash: with sixty views the noise in the dark averages out,
and one flash short enough to burn nothing does as well as two. What two are worth on a real thing is not measured: **there is no
film with two lengths yet.**

Real films with one length, frames kept back told by the rest, in levels of 255: the pencil case (1.5 ms, 32 % of the views burnt, but on
the paper, not on the case) 4.86 as it was, 4.62 with black at 16 and white at 235, 4.73 by exposure too, which is therefore not taken.

The fuller of the two with the board taken away for 12 s of every 20 (its corners not looked at; a tenth of the frames,
the quick cloud; against the full one made with the board, 2026-12-29):

| | Frames with a pose | Of the case | Off the full cloud, median / 90 % |
|---|---|---|---|
| the board always there | 868 of 893 | 99 % | 0.07 / 0.21 mm |
| taken away, by the board alone | 342 | 81 % | 0.11 / 0.30 mm |
| taken away, the tracker filling in | 856 | 99 % | 0.09 / 0.25 mm |

This is kind to the tracker: nobody asked the print for a pose, but it lay there and was followed as any other picture. **No
film with the board really out of sight was tried.** The thing itself must still stand on the board.

```
gpy test_postscan.py                        the parts, on known data; some five minutes
gpy synth.py <dir> --body box --frames 800  a synthetic scan (`--down 180`: turned over)
gpy synth.py <dir> --pair                   the same by two phones
gpy synth.py <dir> --judge <dir>.post       what came out of it against the truth
gpy synth.py - --reach --body posts         what one phone and what two can see of a body, nothing written
gpy synth_flash.py <dir>                    the colours alone, under every way to flash; `--only` for one of them, some four minutes each
```

## Known to be weak

- Shiny and thin things: a ring or a chain comes out as crumbs or not at all.
- A thin part's sides are kept at least 0.8 mm apart, so a thinner wall comes out thicker. `--whole` takes for the part what lies
  within 4 mm behind it or on it: something else pressed close to it goes along. And it looks for the part about the middle of
  the whole: a door far from there it will not find.
- Two scans of something soft: turned over it is another shape, and `join.py` says so and stops.
- A plain box or cylinder of one colour cannot be joined: it fits itself in several ways. Put a mark on it.
- The board's own corners must be seen, 12 or nearly half of them: an object that covers most of the board is refused.
- A dent some 3 mm wide is left on the pencil case's lid; its cause is not found.
- Not tried on anything yet: a board with few corners, a laser line that stands, a red laser.
- Stereo added next to nothing to the laser on the pencil case (271 points): there it is a check more than a help.
- Time: on the 4.5 minutes of film of the pencil case, with the machine busy with other work, 6 minutes to the passport,
  6 more to the model, 14 more with stereo; the quick map of gaps, 2. The working files take about a gigabyte a scan
  (`work/`, needed only by `join.py`).
